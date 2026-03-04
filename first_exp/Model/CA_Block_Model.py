import torch.nn as nn
import torch
import torch.nn.functional as F
from functools import partial
import math
from encoder import FusionNet
from CA_block import ChannelAggregationFFN
import torch.nn as nn
import torch.nn.parallel
import torch.nn.functional as F
import os
import torch
import math
from torch.nn import Module, Sequential, Conv2d, ReLU,AdaptiveMaxPool2d, AdaptiveAvgPool2d, \
    NLLLoss, BCELoss, CrossEntropyLoss, AvgPool2d, MaxPool2d, Parameter, Linear, Sigmoid, Softmax, Dropout, Embedding
from torch.nn import functional as F
from torch.autograd import Variable
torch_ver = torch.__version__[:3]
from PPA import PPA

class CAM_Module(Module):
    """ Channel attention module"""
    def __init__(self, in_dim):
        super(CAM_Module, self).__init__()
        self.chanel_in = in_dim


        self.gamma = Parameter(torch.zeros(1))
        self.softmax  = Softmax(dim=-1)
    def forward(self,x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X C X C
        """
        m_batchsize, C, height, width = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy)-energy
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(m_batchsize, C, height, width)

        out = self.gamma*out + x
        return out

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = max_out
        x = self.conv1(x)
        return self.sigmoid(x)

class CAM(nn.Module):
    def __init__(self, all_channel):
        super(CAM, self).__init__()
        #self.conv1 = BasicConv2d(all_channel, all_channel, kernel_size=3, padding=1)
        self.conv2 = BasicConv2d(all_channel, all_channel, kernel_size=3, padding=1)
        self.sa = SpatialAttention()
        # self-channel attention
        self.cam = CAM_Module(all_channel)

    def forward(self, x, ir):
        multiplication = x * ir
        summation = self.conv2(x + ir)

        sa = self.sa(multiplication)
        summation_sa = summation.mul(sa)

        sc_feat = self.cam(summation_sa)

        return sc_feat

#将PPA块插入每一次特征提取之后
class Feature_extraction(nn.Module):
    def __init__(self):
        super(Feature_extraction, self).__init__()
        self.conv1_1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(1, 16, 3, 1, 0),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.PPA1 = PPA(16, 16)
        self.ChannelAggregationFFN1 = ChannelAggregationFFN(16)
        self.conv1_2 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(16, 32, 3, 1, 0),
                                     nn.BatchNorm2d(32),
                                     nn.ReLU(),
                                     )
        self.PPA2 = PPA(32, 32)
        self.ChannelAggregationFFN2 = ChannelAggregationFFN(32)
        self.conv1_3 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(32, 48, 3, 1, 0),
                                     nn.BatchNorm2d(48),
                                     nn.ReLU(),
                                     )
        self.PPA3 = PPA(48, 48)
        self.ChannelAggregationFFN3 = ChannelAggregationFFN(48)
        self.conv1_4 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(48, 64, 3, 1, 0),
                                     nn.BatchNorm2d(64),
                                     nn.ReLU(),
                                     )  # output 64*64   # vis
        self.PPA4 = PPA(64, 64)
        self.ChannelAggregationFFN4 = ChannelAggregationFFN(64)


    def forward(self, img):
        conv1 = self.conv1_1(img)
        conv11 = self.PPA1(conv1)
        conv11 = self.ChannelAggregationFFN1(conv11)
        conv2 = self.conv1_2(conv11)
        conv22 = self.PPA2(conv2)
        conv22 = self.ChannelAggregationFFN2(conv22)
        conv3 = self.conv1_3(conv22)
        conv33 = self.PPA3(conv3)
        conv33 = self.ChannelAggregationFFN3(conv33)
        conv4 = self.conv1_4(conv33)
        conv44 = self.PPA4(conv4)
        conv44 = self.ChannelAggregationFFN4(conv44)


        return conv11,conv22,conv33,conv44

class Feature_reconstruction(nn.Module):
    def __init__(self):
        super(Feature_reconstruction, self).__init__()
        self.conv3_1 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(176, 128, 3, 1, 0),
                                     nn.BatchNorm2d(128),
                                     nn.ReLU()
                                     )
        self.conv3_2 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(128, 64, 3, 1, 0),
                                     nn.BatchNorm2d(64),
                                     nn.ReLU()
                                     )
        self.conv3_3 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(64, 32, 3, 1, 0),
                                     nn.BatchNorm2d(32),
                                     nn.ReLU()
                                     )
        self.conv3_4 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(32, 16, 3, 1, 0),
                                     nn.BatchNorm2d(16),
                                     nn.ReLU()
                                     )
        self.conv3_5 = nn.Sequential(nn.ReflectionPad2d(1),
                                     nn.Conv2d(16, 1, 3, 1, 0),
                                     nn.BatchNorm2d(1),
                                     nn.ReLU()
                                     )

    def forward(self, feature):
        conv3_1 = self.conv3_1(feature)
        conv3_2 = self.conv3_2(conv3_1)
        conv3_3 = self.conv3_3(conv3_2)
        conv3_4 = self.conv3_4(conv3_3)
        conv3_5 = self.conv3_5(conv3_4)
        return conv3_5

class FEB(nn.Module):
    def __init__(self):
        super(FEB, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.5),
        )
        self.upsample1 = nn.Sequential(
            # 反卷积层：输入16通道，输出2通道，2x2卷积核，步长2（放大2倍）
            nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2),
            # 批量归一化
            nn.BatchNorm2d(16),
            # ReLU激活函数
            nn.ReLU(),
            # Dropout层（可选，根据需要使用）
            nn.Dropout(0.5),
        )

        # 可选：如果需要恢复到原始尺寸的精细调整
        self.final_conv = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=1, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.Tanh(),
            # 如果是输出层可使用Sigmoid/Tanh等激活函数
            # nn.Sigmoid()
        )
        # self.conv2 = nn.Sequential(
        #     nn.Conv2d(16, 32, 3, 1, 1),
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2),
        #     nn.Dropout(0.5),
        # )
        # self.conv3 = nn.Sequential(
        #     nn.Conv2d(32, 48, 3, 1, 1),
        #     nn.BatchNorm2d(48),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2),
        #     nn.Dropout(0.5),
        #
        # )
        # self.conv4 = nn.Sequential(
        #     nn.Conv2d(48, 64, 3, 1, 1, ),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=2),
        #     nn.Dropout(0.5),
        # )
    def forward(self, feature):
        conv3_1 = self.conv1(feature)
        conv3_2 = self.upsample1(conv3_1)
        conv3_3 = self.final_conv(conv3_2)


        # conv3_5 = self.conv3_5(conv3_4)
        return conv3_2

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        self.feature = Feature_extraction()
        self.reconstruction = Feature_reconstruction()
        self.FEB = FEB()

        self.CAM1 = CAM(16)
        self.CAM2 = CAM(32)
        self.CAM3 = CAM(48)
        self.CAM4 = CAM(64)

    def forward(self, infrared, visible):
        fu = torch.cat((infrared, visible), dim=1)
        fu1 = self.FEB(fu)

        ir1, ir2, ir3, ir4 = self.feature(infrared)
        v1, v2, v3, v4 = self.feature(visible)


        fusion1 = self.CAM1(ir1, v1)
        fusion11 = torch.cat((fu1, fusion1), dim=1)
        fusion2 = self.CAM2(ir2, v2)
        fusion22 = torch.cat((fusion11, fusion2), dim=1)
        fusion3 = self.CAM3(ir3, v3)
        fusion33 = torch.cat((fusion3, fusion22), dim=1)
        fusion4 = self.CAM4(ir4, v4)
        fusion44 = torch.cat((fusion4, fusion33), dim=1)



        fusion_image = self.reconstruction(fusion44)
        return fusion_image

class  D_IR(nn.Module):
    def __init__(self):
        super( D_IR, self).__init__()
        fliter = [1,16,32,64,128]
        kernel_size = 3
        stride = 2
        self.l1 = ConvLayer_dis(fliter[0], fliter[1], kernel_size, stride, use_Leakyrelu=True)
        self.l2 = ConvLayer_dis(fliter[1], fliter[2], kernel_size, stride, use_Leakyrelu=True)
        self.l3 = ConvLayer_dis(fliter[2], fliter[3], kernel_size, stride, use_Leakyrelu=True)
        self.l4 = ConvLayer_dis(fliter[3], fliter[4], kernel_size, stride, use_Leakyrelu=False)
        self.tanh = nn.Tanh()

    def forward(self, x):
        out = self.l1(x)
        out = self.l2(out)
        out = self.l3(out)
        out = self.l4(out)
        out =self.tanh(out)

        return out

class  D_VI(nn.Module):
    def __init__(self):
        super( D_VI, self).__init__()
        fliter = [1,16,32,64,128]
        kernel_size = 3
        stride = 2
        self.l1 = ConvLayer_dis(fliter[0], fliter[1], kernel_size, stride, use_Leakyrelu=True)
        self.l2 = ConvLayer_dis(fliter[1], fliter[2], kernel_size, stride, use_Leakyrelu=True)
        self.l3 = ConvLayer_dis(fliter[2], fliter[3], kernel_size, stride, use_Leakyrelu=True)
        self.l4 = ConvLayer_dis(fliter[3], fliter[4], kernel_size, stride, use_Leakyrelu=False)
        self.tanh = nn.Tanh()
    def forward(self, x):
        out = self.l1(x)
        out = self.l2(out)
        out = self.l3(out)
        out = self.l4(out)
        out = self.tanh(out)

        return out

class ConvLayer_dis(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, use_Leakyrelu=True):
        super(ConvLayer_dis, self).__init__()

        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.use_Leakyrelu = use_Leakyrelu
        self.LeakyReLU=nn.LeakyReLU(0.2)
    def forward(self, x):

        out = self.conv2d(x)
        if self.use_Leakyrelu is True:
            out = self.LeakyReLU(out)
        return out

if __name__ == '__main__':
    a = torch.rand(1,1,356,356)
    b = torch.rand(1, 1, 356, 356)
    m = Generator()
    out = m(a,b)
    print(out.size())