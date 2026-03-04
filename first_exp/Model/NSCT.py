
import torch.nn as nn
import torch.nn.parallel
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch_ver = torch.__version__[:3]
from PPA import PPA_cu,PPA_xi
from ReFusion import AFM
from nsct_git import myNSCTd,myNSCTr
import cv2
from args import args

class Low_Fusion(nn.Module):
    def __init__(self):
        super(Low_Fusion, self).__init__()

    def forward(self, infrared, visible):

        fused_d = (infrared + visible) / 2

        return fused_d

def load_image(path, gray=True):
    """
    读取图像，默认转为灰度
    """
    if gray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img.astype(np.float32) / 255.0  # 归一化

class High_Fusion(nn.Module):
    def __init__(self):
        super(High_Fusion, self).__init__()

    def forward(self, infrared, visible):

        fused_h = np.maximum(np.abs(infrared), np.abs(visible)) * np.sign(infrared + visible)

        return fused_h


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.highfusion = High_Fusion()
        self.lowfusion = Low_Fusion()
        self.afm1 = AFM(16)
        self.PPA_cu = PPA_cu(16, 16)
        self.PPA_xi = PPA_xi(16, 16)

        self.conv = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.conv_1 = nn.Sequential(
            nn.Conv2d(128, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.conv_2 = nn.Sequential(
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.ReLU()
        )

    def forward(self, infrared, visible):  ## ir = pet vi = ct

        infrared_num = infrared[0, 0].cpu().numpy()  # shape 变为 [356, 356]
        visible_num = visible[0, 0].cpu().numpy()  # shape 变为 [356, 356]
        B = infrared.shape[0]  # 动态获取实际 batch size
        # infrared = infrared.squeeze().cpu().numpy()  # -> shape: (356, 356)
        # visible = visible.squeeze().cpu().numpy()  # -> shape: (356, 356)

        ################### NSCT分解 融合 重构 begin ###############################
        [ir_Insp, ir_Insct] = myNSCTd(infrared_num,levels = [2, 1],pfiltername='pyr',dfiltername='pkva',type='NSCT')
        [vi_Insp, vi_Insct] = myNSCTd(visible_num,levels = [2, 1],pfiltername='pyr',dfiltername='pkva',type='NSCT')

        ir_low = ir_Insct[0]

        ir_high_level1_1 = ir_Insct[1][0]
        ir_high_level1_2 = ir_Insct[1][1]
        ir_high_level1_3 = ir_Insct[1][2]
        ir_high_level1_4 = ir_Insct[1][3]

        ir_high_level2_1 = ir_Insct[2][0]
        ir_high_level2_2 = ir_Insct[2][1]

        vi_low = vi_Insct[0]
        vi_high_level1_1 = vi_Insct[1][0]
        vi_high_level1_2 = vi_Insct[1][1]
        vi_high_level1_3 = vi_Insct[1][2]
        vi_high_level1_4 = vi_Insct[1][3]

        vi_high_level2_1 = vi_Insct[2][0]
        vi_high_level2_2 = vi_Insct[2][1]

        fusion_low_nsct = self.lowfusion(ir_low, vi_low)

        fusion_high_level1_1_nsct = self.highfusion(ir_high_level1_1, vi_high_level1_1)
        fusion_high_level1_2_nsct = self.highfusion(ir_high_level1_2, vi_high_level1_2)
        fusion_high_level1_3_nsct = self.highfusion(ir_high_level1_3, vi_high_level1_3)
        fusion_high_level1_4_nsct = self.highfusion(ir_high_level1_4, vi_high_level1_4)

        fusion_high_level2_1_nsct = self.highfusion(ir_high_level2_1, vi_high_level2_1)
        fusion_high_level2_2_nsct = self.highfusion(ir_high_level2_2, vi_high_level2_2)

        Insct_re = []
        Insct_re.append(fusion_low_nsct)

        # 第一层高频分量（4个方向）
        level1 = [fusion_high_level1_1_nsct, fusion_high_level1_2_nsct, fusion_high_level1_3_nsct,
                  fusion_high_level1_4_nsct]
        Insct_re.append(level1)

        # 第二层高频分量（2个方向）
        level2 = [fusion_high_level2_1_nsct, fusion_high_level2_2_nsct]
        Insct_re.append(level2)
        Insct_re = tensor_to_numpy_recursive(Insct_re)
        reconstructed_img = myNSCTr(Insct_re, levels=[2, 1], pfiltername='pyr', dfiltername='pkva', type='NSCT')
        ###################end##################
        # components_ir = [
        #     ir_low,
        #     ir_high_level1_1, ir_high_level1_2, ir_high_level1_3, ir_high_level1_4,
        #     ir_high_level2_1, ir_high_level2_2
        # ]
        #
        # components_vi = [
        #     vi_low,
        #     vi_high_level1_1, vi_high_level1_2, vi_high_level1_3, vi_high_level1_4,
        #     vi_high_level2_1, vi_high_level2_2
        # ]
        # # 添加 batch 和 channel 维度（每个变成 [1, 1, H, W]）
        # components_expanded_ir = [np.tile(comp[np.newaxis, np.newaxis, :, :], (B, 16, 1, 1)) for comp in components_ir]
        #
        # components_expanded_vi = [np.tile(comp[np.newaxis, np.newaxis, :, :], (B, 16, 1, 1)) for comp in components_vi]
        #
        # en_ir_low = self.PPA_cu(torch.from_numpy(components_expanded_ir[0]).float().to(device))
        #
        # en_ir_high_level1_1 = self.PPA_xi(torch.from_numpy(components_expanded_ir[1]).float().to(device))
        # en_ir_high_level1_2 = self.PPA_xi(torch.from_numpy(components_expanded_ir[2]).float().to(device))
        # en_ir_high_level1_3 = self.PPA_xi(torch.from_numpy(components_expanded_ir[3]).float().to(device))
        # en_ir_high_level1_4 = self.PPA_xi(torch.from_numpy(components_expanded_ir[4]).float().to(device))
        #
        # en_ir_high_level2_1 = self.PPA_xi(torch.from_numpy(components_expanded_ir[5]).float().to(device))
        # en_ir_high_level2_2 = self.PPA_xi(torch.from_numpy(components_expanded_ir[6]).float().to(device))
        #
        # en_vi_low = self.PPA_cu(torch.from_numpy(components_expanded_vi[0]).float().to(device))
        #
        # en_vi_high_level1_1 = self.PPA_xi(torch.from_numpy(components_expanded_vi[1]).float().to(device))
        # en_vi_high_level1_2 = self.PPA_xi(torch.from_numpy(components_expanded_vi[2]).float().to(device))
        # en_vi_high_level1_3 = self.PPA_xi(torch.from_numpy(components_expanded_vi[3]).float().to(device))
        # en_vi_high_level1_4 = self.PPA_xi(torch.from_numpy(components_expanded_vi[4]).float().to(device))
        #
        # en_vi_high_level2_1 = self.PPA_xi(torch.from_numpy(components_expanded_vi[5]).float().to(device))
        # en_vi_high_level2_2 = self.PPA_xi(torch.from_numpy(components_expanded_vi[6]).float().to(device))
        #
        # fusion_high_level1_1 = torch.concat((en_ir_high_level1_1, en_vi_high_level1_1),1)
        # fusion_high_level1_2 = torch.concat((en_ir_high_level1_2, en_vi_high_level1_2),1)
        # fusion_high_level1_3 = torch.concat((en_ir_high_level1_3, en_vi_high_level1_3),1)
        # fusion_high_level1_4 = torch.concat((en_ir_high_level1_4, en_vi_high_level1_4),1)
        #
        # fusion_high_level2_1 = torch.concat((en_ir_high_level2_1, en_vi_high_level2_1),1)
        # fusion_high_level2_2 = torch.concat((en_ir_high_level2_2, en_vi_high_level2_2),1)
        #
        # fusion_high_level1_1 = self.conv(fusion_high_level1_1)
        # fusion_high_level1_2 = self.conv(fusion_high_level1_2)
        # fusion_high_level1_3 = self.conv(fusion_high_level1_3)
        # fusion_high_level1_4 = self.conv(fusion_high_level1_4)
        #
        # fusion_high_level2_1 = self.conv(fusion_high_level2_1)
        # fusion_high_level2_2 = self.conv(fusion_high_level2_2)
        #
        # fusion_high_level_1_total = torch.concat((fusion_high_level1_1,fusion_high_level1_2,fusion_high_level1_3,fusion_high_level1_4),1)
        # fusion_high_level_2_total = torch.concat((fusion_high_level2_1,fusion_high_level2_2),1)
        # fusion_low = self.afm1(en_ir_low, en_vi_low)
        #
        # fused = torch.concat((fusion_high_level_1_total,fusion_high_level_2_total,fusion_low),1)
        # fused = self.conv_1(fused)

        reconstructed_img = torch.from_numpy(reconstructed_img).float().to(device)  # shape [356, 356]
        reconstructed_img = reconstructed_img.unsqueeze(0).unsqueeze(0)  # shape [1, 1, 356, 356]
        reconstructed_img = reconstructed_img.repeat(B, 1, 1, 1)  # shape [B, 16, 356, 356]

        # fused = torch.concat((fused,reconstructed_img),1)
        #
        # fused = self.conv_2(fused)

        return reconstructed_img

def tensor_to_numpy_recursive(obj):
    if isinstance(obj, list):
        return [tensor_to_numpy_recursive(item) for item in obj]
    elif hasattr(obj, 'detach'):
        return obj.detach().cpu().numpy()
    else:
        return obj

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