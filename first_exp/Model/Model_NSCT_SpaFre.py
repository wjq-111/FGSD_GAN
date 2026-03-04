import torch.nn as nn
# import torch.nn.parallel
import torch
import torch.nn.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import numpy as np
# import matplotlib
#
# matplotlib.use('Agg')
import matplotlib.pyplot as plt

# torch_ver = torch.__version__[:3]
from PPA import PPA_cu, PPA_xi
from ReFusion import AFM
from nsct_git import myNSCTd, myNSCTr
import cv2
from args import args


class Low_Fusion(nn.Module):
    def __init__(self):
        super(Low_Fusion, self).__init__()

    def forward(self, low_freq1, low_freq2):
        # Average fusion for low-frequency components
        fused_d = (low_freq1 + low_freq2) / 2
        return fused_d
# def load_image(path, gray=True):
#     """
#     读取图像，默认转为灰度
#     """
#     if gray:
#         img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#     else:
#         img = cv2.imread(path, cv2.IMREAD_COLOR)
#     if img is None:
#         raise FileNotFoundError(f"Cannot read image: {path}")
#     return img.astype(np.float32) / 255.0  # 归一化


class High_Fusion(nn.Module):
    def __init__(self):
        super(High_Fusion, self).__init__()

    def forward(self, high_freq1, high_freq2):
        # Choose-max fusion for high-frequency components
        fused_h = np.maximum(np.abs(high_freq1), np.abs(high_freq2)) * np.sign(high_freq1 + high_freq2)
        return fused_h


def mean_channels(F):
    assert (F.dim() == 4)
    spatial_sum = F.sum(3, keepdim=True).sum(2, keepdim=True)
    return spatial_sum / (F.size(2) * F.size(3))


def stdv_channels(F):
    assert (F.dim() == 4)
    F_mean = mean_channels(F)
    F_variance = (F - F_mean).pow(2).sum(3, keepdim=True).sum(2, keepdim=True) / (F.size(2) * F.size(3))
    return F_variance.pow(0.5)


class SpaFre(nn.Module):
    def __init__(self, channels):
        super(SpaFre, self).__init__()
        self.spa_att = nn.Sequential(nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=True),
                                     nn.LeakyReLU(0.1),
                                     nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1, bias=True),
                                     nn.Sigmoid())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.contrast = stdv_channels
        self.cha_att = nn.Sequential(nn.Conv2d(channels * 2, channels // 2, kernel_size=1, padding=0, bias=True),
                                     nn.LeakyReLU(0.1),
                                     nn.Conv2d(channels // 2, channels * 2, kernel_size=1, padding=0, bias=True),
                                     nn.Sigmoid())
        self.post = nn.Conv2d(channels * 2, channels, 3, 1, 1)

    def forward(self, spa_feat, freq_feat):  # , i
        spa_map = self.spa_att(spa_feat - freq_feat)
        spa_res = freq_feat * spa_map + spa_feat
        cat_f = torch.cat([spa_res, freq_feat], 1)
        cha_res = self.post(self.cha_att(self.contrast(cat_f) + self.avgpool(cat_f)) * cat_f)

        return cha_res


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.highfusion = High_Fusion()
        self.lowfusion = Low_Fusion()

        # 1. Initial feature extraction for 1-channel raw inputs to 16-channel features for AFM
        # Both PET and MRI are 1-channel grayscale images
        self.ir_initial_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.vi_initial_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.afm1 = AFM(16)  # AFM takes 16-channel inputs, outputs dim*2 = 32 channels

        # 2. Conv layer to reduce AFM output channels from 32 to 16 for PPA_xi
        self.afm_output_conv = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0),  # 1x1 conv for channel reduction
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.PPA_xi = PPA_xi(16, 16)  # PPA_xi expects 16 input channels and outputs 16 channels

        # 3. Conv layer to transform 1-channel NSCT reconstructed image to 16 channels for later concatenation
        self.nsct_freq_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=1, stride=1, padding=0),  # 保持1x1卷积核
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        # 4. Instantiate SpaFre with expected channel count (16), as its inputs will be 16 channels.
        #    Its output (cha_res) will also be 'channels' (16) channels.
        self.spafre = SpaFre(16)

        # Final output conv layers for the Generator
        # These convs operate on the concatenated features (freq_features and spatial_features)
        # which will be 16 + 16 = 32 channels.
        self.final_conv1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        # 修改最终输出层，使用Sigmoid替代ReLU以保留更多细节
        self.final_conv2 = nn.Sequential(
            nn.Conv2d(16, 1, 3, 1, 1),
            nn.Sigmoid()  # 使用Sigmoid而非ReLU，确保值域在[0,1]间，保留更多背景细节
        )

    def forward(self, ct, pet):  ## ct is MRI, pet is CT from the original dataset pair

        # Convert raw 1-channel inputs to 16-channel features for spatial path
        ct_spa_features = self.ir_initial_conv(ct)
        pet_spa_features = self.vi_initial_conv(pet)

        # List to hold reconstructed frequency features for the batch
        reconstructed_freq_features_batch = []

        for i in range(ct.size(0)):  # Iterate through the batch
            ct_num = ct[i, 0].cpu().numpy()
            pet_num = pet[i, 0].cpu().numpy()

            ################### NSCT decomposition, fusion, reconstruction begin ###############################
            [ct_Insp, ct_Insct] = myNSCTd(ct_num, levels=[3], pfiltername='pyr', dfiltername='pkva',
                                          type='NSCT')
            [pet_Insp, pet_Insct] = myNSCTd(pet_num, levels=[3], pfiltername='pyr', dfiltername='pkva',
                                          type='NSCT')

            ct_low = ct_Insct[0]

            ct_high_level1_1 = ct_Insct[1][0]
            ct_high_level1_2 = ct_Insct[1][1]
            ct_high_level1_3 = ct_Insct[1][2]
            ct_high_level1_4 = ct_Insct[1][3]
            ct_high_level1_5 = ct_Insct[1][4]
            ct_high_level1_6 = ct_Insct[1][5]
            ct_high_level1_7 = ct_Insct[1][6]
            ct_high_level1_8 = ct_Insct[1][7]

            # ct_high_level2_1 = ct_Insct[2][0]
            # ct_high_level2_2 = ct_Insct[2][1]
            # ct_high_level2_3 = ct_Insct[2][2]
            # ct_high_level2_4 = ct_Insct[2][3]
            # ct_high_level2_5 = ct_Insct[2][4]
            # ct_high_level2_6 = ct_Insct[2][5]
            # ct_high_level2_7 = ct_Insct[2][6]
            # ct_high_level2_8 = ct_Insct[2][7]

            pet_low = pet_Insct[0]

            pet_high_level1_1 = pet_Insct[1][0]
            pet_high_level1_2 = pet_Insct[1][1]
            pet_high_level1_3 = pet_Insct[1][2]
            pet_high_level1_4 = pet_Insct[1][3]
            pet_high_level1_5 = pet_Insct[1][4]
            pet_high_level1_6 = pet_Insct[1][5]
            pet_high_level1_7 = pet_Insct[1][6]
            pet_high_level1_8 = pet_Insct[1][7]

            # pet_high_level2_1 = pet_Insct[2][0]
            # pet_high_level2_2 = pet_Insct[2][1]
            # pet_high_level2_3 = pet_Insct[2][2]
            # pet_high_level2_4 = pet_Insct[2][3]
            # pet_high_level2_5 = pet_Insct[2][4]
            # pet_high_level2_6 = pet_Insct[2][5]
            # pet_high_level2_7 = pet_Insct[2][6]
            # pet_high_level2_8 = pet_Insct[2][7]

            # Low-frequency fusion
            fusion_low_nsct = self.lowfusion(ct_low, pet_low)

            fusion_high_level1_1_nsct = self.highfusion(ct_high_level1_1, pet_high_level1_1)
            fusion_high_level1_2_nsct = self.highfusion(ct_high_level1_2, pet_high_level1_2)
            fusion_high_level1_3_nsct = self.highfusion(ct_high_level1_3, pet_high_level1_3)
            fusion_high_level1_4_nsct = self.highfusion(ct_high_level1_4, pet_high_level1_4)
            fusion_high_level1_5_nsct = self.highfusion(ct_high_level1_5, pet_high_level1_5)
            fusion_high_level1_6_nsct = self.highfusion(ct_high_level1_6, pet_high_level1_6)
            fusion_high_level1_7_nsct = self.highfusion(ct_high_level1_7, pet_high_level1_7)
            fusion_high_level1_8_nsct = self.highfusion(ct_high_level1_8, pet_high_level1_8)

            # fusion_high_level2_1_nsct = self.highfusion(ct_high_level2_1, pet_high_level2_1)
            # fusion_high_level2_2_nsct = self.highfusion(ct_high_level2_2, pet_high_level2_2)
            # fusion_high_level2_3_nsct = self.highfusion(ct_high_level2_3, pet_high_level2_3)
            # fusion_high_level2_4_nsct = self.highfusion(ct_high_level2_4, pet_high_level2_4)
            # fusion_high_level2_5_nsct = self.highfusion(ct_high_level2_5, pet_high_level2_5)
            # fusion_high_level2_6_nsct = self.highfusion(ct_high_level2_6, pet_high_level2_6)
            # fusion_high_level2_7_nsct = self.highfusion(ct_high_level2_7, pet_high_level2_7)
            # fusion_high_level2_8_nsct = self.highfusion(ct_high_level2_8, pet_high_level2_8)

            Insct_re = []
            Insct_re.append(fusion_low_nsct)

            # High-frequency components level 1 (8 directions)
            level1 = [fusion_high_level1_1_nsct, fusion_high_level1_2_nsct, fusion_high_level1_3_nsct,
                      fusion_high_level1_4_nsct,
                      fusion_high_level1_5_nsct, fusion_high_level1_6_nsct, fusion_high_level1_7_nsct,
                      fusion_high_level1_8_nsct]
            Insct_re.append(level1)

            # High-frequency components level 2 (8 directions)
            # level2 = [fusion_high_level2_1_nsct, fusion_high_level2_2_nsct, fusion_high_level2_3_nsct,
            #           fusion_high_level2_4_nsct,
            #           fusion_high_level2_5_nsct, fusion_high_level2_6_nsct, fusion_high_level2_7_nsct,
            #           fusion_high_level2_8_nsct]
            # Insct_re.append(level2)

            # Reconstruct NSCT image (numpy and 1-channel)
            reconstructed_img_np_single = myNSCTr(Insct_re, levels=[3], pfiltername='pyr', dfiltername='pkva',
                                                  type='NSCT')

            # Convert numpy to tensor and add batch dimension (B, C, H, W) for single image
            if len(reconstructed_img_np_single.shape) == 2:  # (H, W)
                reconstructed_img_tensor_single = torch.from_numpy(reconstructed_img_np_single).float().unsqueeze(
                    0).unsqueeze(0)  # -> (1, 1, H, W)
            else:  # Assuming (C, H, W) already, then just add batch dim -> (1, C, H, W)
                reconstructed_img_tensor_single = torch.from_numpy(reconstructed_img_np_single).float().unsqueeze(0)

            # Ensure reconstructed_img_tensor_single is on the same device as inputs
            reconstructed_img_tensor_single = reconstructed_img_tensor_single.to(ct.device)
            reconstructed_freq_features_batch.append(reconstructed_img_tensor_single)

        # Stack the list into a single batch tensor
        reconstructed_freq_features = torch.cat(reconstructed_freq_features_batch, dim=0)

        # Merge AFM and PPA features from spatial path
        merged_spa_features = self.afm1(ct_spa_features, pet_spa_features)
        merged_spa_features = self.afm_output_conv(merged_spa_features)
        ppa_spa_features = self.PPA_xi(merged_spa_features)

        # Process NSCT reconstructed image through conv to get freq features
        freq_features = self.nsct_freq_conv(reconstructed_freq_features)

        # Apply SpaFre on both spatial and frequency paths
        spafreq_features = self.spafre(ppa_spa_features, freq_features)

        # Concatenate the features from all branches
        concat_features = torch.cat([spafreq_features, freq_features], dim=1)

        # Final processing
        out = self.final_conv1(concat_features)
        out = self.final_conv2(out)

        return out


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
    a = torch.rand(1, 1, 356, 356).cuda()
    b = torch.rand(1, 1, 356, 356).cuda()
    m = Generator().cuda()
    out = m(a, b)
    print(out.size())