import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# class SpatialAttentionModule(nn.Module):
#     def __init__(self):
#         super(SpatialAttentionModule, self).__init__()
#         self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         avgout = torch.mean(x, dim=1, keepdim=True)
#         maxout, _ = torch.max(x, dim=1, keepdim=True)
#         out = torch.cat([avgout, maxout], dim=1)
#         out = self.sigmoid(self.conv2d(out))
#         return out * x


class PPA_xi(nn.Module):
    def __init__(self, in_features, filters) -> None:
         super().__init__()
         self.lga2 = LocalGlobalAttention(filters, 2)
         self.lga4 = LocalGlobalAttention(filters, 4)
    def forward(self, ct):
        x_lga2 = self.lga2(ct)
        return x_lga2

class PPA_cu(nn.Module):
    def __init__(self, in_features, filters) -> None:
         super().__init__()
         self.lga2 = LocalGlobalAttention(filters, 2)
         self.lga4 = LocalGlobalAttention(filters, 4)

    def forward(self, pet):
        x_lga4 = self.lga4(pet)
        return x_lga4

class LocalGlobalAttention(nn.Module):
    def __init__(self, output_dim, patch_size):
        super().__init__()
        self.output_dim = output_dim
        self.patch_size = patch_size
        self.mlp1 = nn.Linear(patch_size*patch_size, output_dim // 2)
        self.norm = nn.LayerNorm(output_dim // 2)
        self.mlp2 = nn.Linear(output_dim // 2, output_dim)
        self.conv = nn.Conv2d(output_dim, output_dim, kernel_size=1)
        self.prompt = torch.nn.parameter.Parameter(torch.randn(output_dim, requires_grad=True))
        self.top_down_transform = torch.nn.parameter.Parameter(torch.eye(output_dim), requires_grad=True)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        B, H, W, C = x.shape
        P = self.patch_size

        # Local branch
        local_patches = x.unfold(1, P, P).unfold(2, P, P)  # (B, H/P, W/P, P, P, C)
        local_patches = local_patches.reshape(B, -1, P*P, C)  # (B, H/P*W/P, P*P, C)
        local_patches = local_patches.mean(dim=-1)  # (B, H/P*W/P, P*P)

        local_patches = self.mlp1(local_patches)  # (B, H/P*W/P, input_dim // 2)
        local_patches = self.norm(local_patches)  # (B, H/P*W/P, input_dim // 2)
        local_patches = self.mlp2(local_patches)  # (B, H/P*W/P, output_dim)

        local_attention = F.softmax(local_patches, dim=-1)  # (B, H/P*W/P, output_dim)
        local_out = local_patches * local_attention # (B, H/P*W/P, output_dim)
        a = F.normalize(local_out, dim=-1)
        b = F.normalize(self.prompt[None, ..., None], dim=1)
        cos_sim = a @ b  # B, N, 1
        mask = cos_sim.clamp(0, 1)
        local_out = local_out * mask
        local_out = local_out @ self.top_down_transform

        # Restore shapes
        local_out = local_out.reshape(B, H // P, W // P, self.output_dim)  # (B, H/P, W/P, output_dim)
        local_out = local_out.permute(0, 3, 1, 2)
        local_out = F.interpolate(local_out, size=(H, W), mode='bilinear', align_corners=False)
        output = self.conv(local_out)

        return output

# class Bag(nn.Module):
#     def __init__(self):
#         super(Bag, self).__init__()
#     def forward(self, p, i, d):
#         edge_att = torch.sigmoid(d)
#         return edge_att * p + (1 - edge_att) * i


# def build_act_layer(act_type):
#     #Build activation layer
#     if act_type is None:
#         return nn.Identity()
#     assert act_type in ['GELU', 'ReLU', 'SiLU']
#     if act_type == 'SiLU':
#         return nn.SiLU()
#     elif act_type == 'ReLU':
#         return nn.ReLU()
#     else:
#         return nn.GELU()

# class ElementScale(nn.Module):
#     #A learnable element-wise scaler.
#
#     def __init__(self, embed_dims, init_value=0., requires_grad=True):
#         super(ElementScale, self).__init__()
#         self.scale = nn.Parameter(
#             init_value * torch.ones((1, embed_dims, 1, 1)),
#             requires_grad=requires_grad
#         )
#
#     def forward(self, x):
#         return x * self.scale

#通道注意力
# class ChannelAggregationFFN(nn.Module):
#
#     def __init__(self,
#                  embed_dims,
#                  kernel_size=3,
#                  act_type='GELU',
#                  ffn_drop=0.):
#         super(ChannelAggregationFFN, self).__init__()
#
#         self.embed_dims = embed_dims
#         self.feedforward_channels = int(embed_dims * 4)
#
#         self.fc1 = nn.Conv2d(
#             in_channels=embed_dims,
#             out_channels=self.feedforward_channels,
#             kernel_size=1)
#         self.dwconv = nn.Conv2d(
#             in_channels=self.feedforward_channels,
#             out_channels=self.feedforward_channels,
#             kernel_size=kernel_size,
#             stride=1,
#             padding=kernel_size // 2,
#             bias=True,
#             groups=self.feedforward_channels)
#         self.act = build_act_layer(act_type)
#         self.fc2 = nn.Conv2d(
#             in_channels=self.feedforward_channels,
#             out_channels=embed_dims,
#             kernel_size=1)
#         self.drop = nn.Dropout(ffn_drop)
#
#         self.decompose = nn.Conv2d(
#             in_channels=self.feedforward_channels,  # C -> 1
#             out_channels=1, kernel_size=1,
#         )
#         self.sigma = ElementScale(
#             self.feedforward_channels, init_value=1e-5, requires_grad=True)
#         self.decompose_act = build_act_layer(act_type)
#
#     def feat_decompose(self, x):
#         # x_d: [B, C, H, W] -> [B, 1, H, W]
#         x = x + self.sigma(x - self.decompose_act(self.decompose(x)))
#         return x
#
#     def forward(self, x):
#         # proj 1
#         x = self.fc1(x)
#         x = self.dwconv(x)
#         x = self.act(x)
#         x = self.drop(x)
#         # proj 2
#         x = self.feat_decompose(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x


# class conv_block(nn.Module):
#     def __init__(self,
#                  in_features,
#                  out_features,
#                  kernel_size=(3, 3),
#                  stride=(1, 1),
#                  padding=(1, 1),
#                  dilation=(1, 1),
#                  norm_type='bn',
#                  activation=True,
#                  use_bias=True,
#                  groups = 1
#                  ):
#         super().__init__()
#         self.conv = nn.Conv2d(in_channels=in_features,
#                               out_channels=out_features,
#                               kernel_size=kernel_size,
#                               stride=stride,
#                               padding=padding,
#                               dilation=dilation,
#                               bias=use_bias,
#                               groups = groups)
#
#         self.norm_type = norm_type
#         self.act = activation
#
#         if self.norm_type == 'gn':
#             self.norm = nn.GroupNorm(32 if out_features >= 32 else out_features, out_features)
#         if self.norm_type == 'bn':
#             self.norm = nn.BatchNorm2d(out_features)
#         if self.act:
#             # self.relu = nn.GELU()
#             self.relu = nn.ReLU(inplace=False)
#
#
#     def forward(self, x):
#         x = self.conv(x)
#         if self.norm_type is not None:
#             x = self.norm(x)
#         if self.act:
#             x = self.relu(x)
#         return x


# class MDCR(nn.Module):
#     def __init__(self, in_features, out_features, norm_type='bn', activation=True, rate=[1, 6, 12, 18]):
#         super().__init__()
#
#         self.block1 = conv_block(
#             in_features=in_features//4,
#             out_features=out_features//4,
#             padding=rate[0],
#             dilation=rate[0],
#             norm_type=norm_type,
#             activation=activation,
#             groups = 128
#             )
#         self.block2 = conv_block(
#             in_features=in_features//4,
#             out_features=out_features//4,
#             padding=rate[1],
#             dilation=rate[1],
#             norm_type=norm_type,
#             activation=activation,
#             groups=128
#             )
#         self.block3 = conv_block(
#             in_features=in_features//4,
#             out_features=out_features//4,
#             padding=rate[2],
#             dilation=rate[2],
#             norm_type=norm_type,
#             activation=activation,
#             groups=128
#             )
#         self.block4 = conv_block(
#             in_features=in_features//4,
#             out_features=out_features//4,
#             padding=rate[3],
#             dilation=rate[3],
#             norm_type=norm_type,
#             activation=activation,
#             groups=128
#             )
#         self.out_s = conv_block(
#             in_features=4,
#             out_features=4,
#             kernel_size=(1, 1),
#             padding=(0, 0),
#             norm_type=norm_type,
#             activation=activation,
#         )
#         self.out = conv_block(
#             in_features=out_features,
#             out_features=out_features,
#             kernel_size=(1, 1),
#             padding=(0, 0),
#             norm_type=norm_type,
#             activation=activation,
#             )
#
#     def forward(self, x):
#         split_tensors = []
#         x = torch.chunk(x, 4, dim=1)
#         x1 = self.block1(x[0])
#         x2 = self.block2(x[1])
#         x3 = self.block3(x[2])
#         x4 = self.block4(x[3])
#         for channel in range(x1.size(1)):
#             channel_tensors = [tensor[:, channel:channel + 1, :, :] for tensor in [x1, x2, x3, x4]]
#             concatenated_channel = self.out_s(torch.cat(channel_tensors, dim=1))  # 拼接在 batch_size 维度上
#             split_tensors.append(concatenated_channel)
#         x = torch.cat(split_tensors, dim=1)
#         x = self.out(x)
#         return x


