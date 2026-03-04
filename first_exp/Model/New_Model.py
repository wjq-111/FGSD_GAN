
import torch.nn as nn
import torch.nn.parallel
import torch
# do this before importing pylab or pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch_ver = torch.__version__[:3]
from PPA import PPA
from ReFusion import AFM


class FE_pet(nn.Module):
    def __init__(self):
        super(FE_pet, self).__init__()
        self.lf_recons = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=5, stride=1,
                      padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(in_channels=32, out_channels=16, kernel_size=5, stride=1,
                      padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(True)
        )  # output shape (,16,256,256)

        self.one_lf1 = _LFConv1(1, 32)  ## 7×7
        self.one_lf2 = _LFConv2(1, 2)  ## 5×5
        self.adjust_channel = nn.Conv2d(16, 1, 1)

        # self.PPA1 = PPA(16, 16)
        # self.PPA2 = PPA(32, 32)
        # self.PPA3 = PPA(48, 48)
        # self.PPA4 = PPA(64, 64)

    def forward(self, lf_x0):
        ############## CFM begin ##############
        lf1 = self.one_lf1(lf_x0)  ## 7×7
        lf2 = self.one_lf2(lf_x0)  ## 5×5
        x1 = torch.cat((lf1, lf2), dim=1)
        lf_x1 = self.lf_recons(x1)
        ############## CFM over ###############
        # lf_x1_adj = self.adjust_channel(lf_x1)         ##adjust_channel_to_1
        ############## CFM begin ##############
        lf3 = self.one_lf1(lf_x0)  ## 7×7
        lf4 = self.one_lf2(lf_x0)  ## 5×5
        x2 = torch.cat((lf3, lf4), dim=1)
        lf_x2 = self.lf_recons(x2)
        ############## CFM over ##############
        # lf_x2_adj = self.adjust_channel(lf_x2)
        ############## CFM begin ##############
        lf5 = self.one_lf1(lf_x0)  ## 7×7
        lf6 = self.one_lf2(lf_x0)  ## 5×5
        x3 = torch.cat((lf5, lf6), 1)
        lf_x3 = self.lf_recons(x3)
        ############## CFM over ##############
        # lf_x3_adj = self.adjust_channel(lf_x3)
        ############## CFM begin ##############
        lf7 = self.one_lf1(lf_x0)  ## 7×7
        lf8 = self.one_lf2(lf_x0)  ## 5×5
        x4 = torch.cat((lf7, lf8), 1)
        lf_x4 = self.lf_recons(x4)
        ############## CFM over ##############
        # conv44 = self.PPA4(lf_x4)
        return lf_x1, lf_x2, lf_x3, lf_x4


class FE_ct(nn.Module):
    def __init__(self):
        super(FE_ct, self).__init__()
        self.one_hf1 = _HFConv1()  ## 3×3
        self.one_hf2 = _HFConv2()  ## 3×3
        # hf reconstruction
        self.hf_recons = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=128, kernel_size=5, stride=1,
                      padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=5, stride=1,
                      padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=5, stride=1,
                      padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(in_channels=32, out_channels=16, kernel_size=5, stride=1,
                      padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
        )  # output shape (,16,256,256)
        # self.PPA1 = PPA(16, 16)
        # self.PPA2 = PPA(32, 32)
        # self.PPA3 = PPA(48, 48)
        # self.PPA4 = PPA(64, 64)
        self.adjust_channel = nn.Conv2d(16, 1, 1)

    def forward(self, hf_x0):
        ############## FFM begin ##############
        hf1 = self.one_hf1(hf_x0)  ## 3×3
        hf2 = self.one_hf2(hf_x0)  ## 3×3 + 变尺寸
        x1 = torch.cat((hf1, hf2), 1)
        hf_x1 = self.hf_recons(x1)  ## 5×5
        ############## FFM over ##############
        # hf_x1_adj = self.adjust_channel(hf_x1)     ### adjust_channel_to_1
        ############## FFM begin ##############
        hf3 = self.one_hf1(hf_x0)  ## 3×3
        hf4 = self.one_hf2(hf_x0)  ## 3×3 + 变尺寸
        x2 = torch.cat((hf3, hf4), 1)
        hf_x2 = self.hf_recons(x2)  ## 5×5
        ############## FFM over ##############
        # hf_x2_adj = self.adjust_channel(hf_x2)     ### adjust_channel_to_1
        ############## FFM begin ##############
        hf5 = self.one_hf1(hf_x0)  ## 3×3
        hf6 = self.one_hf2(hf_x0)  ## 3×3 + 变尺寸
        x3 = torch.cat((hf5, hf6), 1)
        hf_x3 = self.hf_recons(x3)  ## 5×5
        ############## FFM over ##############
        # hf_x3_adj = self.adjust_channel(hf_x3)     ### adjust_channel_to_1
        ############## FFM begin ##############
        hf7 = self.one_hf1(hf_x0)  ## 3×3
        hf8 = self.one_hf2(hf_x0)  ## 3×3 + 变尺寸
        x4 = torch.cat((hf7, hf8), 1)
        hf_x4 = self.hf_recons(x4)  ## 5×5
        ############## FFM over ##############
        # conv44 = self.PPA4(hf_x4)

        return hf_x1, hf_x2, hf_x3, hf_x4


class _LFConv1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(_LFConv1, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)


class _LFConv2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(_LFConv2, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(2),
            nn.ReLU(True),
            nn.Conv2d(2, 4, 5, 1, 2),
            nn.BatchNorm2d(4),
            nn.ReLU(True),
            nn.Conv2d(4, 8, 5, 1, 2),
            nn.BatchNorm2d(8),
            nn.ReLU(True),
            nn.Conv2d(8, 16, 5, 1, 2),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 32, 5, 1, 2),
            nn.BatchNorm2d(32),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)


class _HFConv1(nn.Module):
    def __init__(self):
        super(_HFConv1, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)


class _HFConv2(nn.Module):
    def __init__(self):
        super(_HFConv2, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )
        self.conv6 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )
        self.pool = nn.MaxPool2d(2, 2)
        # self.up = nn.Upsample(scale_factor=2)

    def upsample(self, x, size):
        return nn.functional.interpolate(x, size, mode='bilinear', align_corners=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.pool(x1)
        x3 = self.conv2(x2)
        x4 = self.conv3(x3)
        x5 = self.upsample(x4, (356, 356))
        x1_2 = self.conv2(x1)
        x5_2 = self.conv6(x5)
        cat = torch.cat((x1_2, x5_2), 1)
        x6 = self.conv4(cat)

        return x6


class Feature_reconstruction(nn.Module):
    def __init__(self):
        super(Feature_reconstruction, self).__init__()
        self.conv3_1 = nn.Sequential(
                                     nn.Conv2d(128, 64, 3, 1, 1),
                                     nn.BatchNorm2d(64),
                                     nn.ReLU()
                                     )
        self.conv3_2 = nn.Sequential(
                                     nn.Conv2d(64, 32, 3, 1, 1),
                                     nn.BatchNorm2d(32),
                                     nn.ReLU()
                                     )
        self.conv3_3 = nn.Sequential(
                                     nn.Conv2d(32, 16, 3, 1, 1),
                                     nn.BatchNorm2d(16),
                                     nn.ReLU()
                                     )
        self.conv3_4 = nn.Sequential(
                                     nn.Conv2d(16, 1, 3, 1, 1),
                                     nn.ReLU()
                                     )
        # self.conv3_5 = nn.Sequential(
        #                              nn.Conv2d(16, 1, 3, 1, 0),
        #                              nn.BatchNorm2d(1),
        #                              nn.ReLU()
        #                              )

    def forward(self, feature):
        conv3_1 = self.conv3_1(feature)
        conv3_2 = self.conv3_2(conv3_1)
        conv3_3 = self.conv3_3(conv3_2)
        conv3_4 = self.conv3_4(conv3_3)
        # conv3_5 = self.conv3_5(conv3_4)
        return conv3_4


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        self.feature_pet = FE_pet()
        self.feature_ct = FE_ct()
        self.reconstruction = Feature_reconstruction()

        self.afm1 = AFM(16)

        self.PPA1 = PPA(32, 32)


    def forward(self, infrared, visible):  ## ir = pet vi = ct
        # fu = torch.cat((infrared, visible), dim=1)
        # fu1 = self.FEB(fu)

        ir1, ir2, ir3, ir4 = self.feature_pet(infrared)
        v1, v2, v3, v4 = self.feature_ct(visible)


        fusion1 = self.afm1(ir1, v1)
        ppa1 = self.PPA1(fusion1)
        fusion2 = self.afm1(ir2, v2)
        ppa2 = self.PPA1(fusion2)
        fusion3 = self.afm1(ir3, v3)
        ppa3 = self.PPA1(fusion3)
        fusion4 = self.afm1(ir4, v4)
        ppa4 = self.PPA1(fusion4)
        fusion = torch.concat((ppa1, ppa2, ppa3, ppa4), dim=1)

        fusion_image = self.reconstruction(fusion)
        return fusion_image


class D_IR(nn.Module):
    def __init__(self):
        super(D_IR, self).__init__()
        fliter = [1, 16, 32, 64, 128]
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


class D_VI(nn.Module):
    def __init__(self):
        super(D_VI, self).__init__()
        fliter = [1, 16, 32, 64, 128]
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
        self.LeakyReLU = nn.LeakyReLU(0.2)

    def forward(self, x):
        out = self.conv2d(x)
        if self.use_Leakyrelu is True:
            out = self.LeakyReLU(out)
        return out


if __name__ == '__main__':
    a = torch.rand(1, 1, 356, 356)
    b = torch.rand(1, 1, 356, 356)
    m = Generator()
    out = m(a, b)
    print(out.size())