from torch import nn
import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class fusion_content_loss(nn.Module):
    def __init__(self, lambda_ct=1, lambda_grad=5, lambda_pet=2, pet_thresh=0.2):
        super(fusion_content_loss, self).__init__()
        self.l2 = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.lambda_ct = lambda_ct
        self.lambda_grad = lambda_grad
        self.lambda_pet = lambda_pet
        self.pet_thresh = pet_thresh
        # self.gradient = gradient()

    def forward(self, ct, pet, fused):
        # 强度损失（保留PET为主，CT为辅）
        intensity_loss = self.l2(fused, pet) + self.lambda_ct * self.l1(fused, ct)
        # 梯度损失
        grad_fused = gradient(fused)
        grad_ref = torch.max(gradient(ct), gradient(pet))
        grad_loss = self.l1(grad_fused, grad_ref)

        total_loss = intensity_loss + self.lambda_grad * grad_loss

        return total_loss, intensity_loss, grad_loss

# class LaplacianGradient(nn.Module):
#     def __init__(self, channels=1):
#         super(LaplacianGradient, self).__init__()
#         kernel = torch.tensor([[1/8, 1/8, 1/8],
#                                [1/8, -1, 1/8],
#                                [1/8, 1/8, 1/8]]).float().view(1, 1, 3, 3)
#         kernel = kernel.repeat(channels, 1, 1, 1)
#         self.filter = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3,
#                                 groups=channels, bias=False)
#         self.filter.weight.data = kernel
#         self.filter.weight.requires_grad = False
#
#     def forward(self, x):
#         return self.filter(x)**2
def gradient(input):
    """
    求图像梯度, sobel算子
    :param input:
    :return:
    """
    filter1 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
    filter2 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
    filter1.weight.data = torch.tensor([
        [-1., 0., 1.],
        [-2., 0., 2.],
        [-1., 0., 1.]
    ]).reshape(1, 1, 3, 3).to(device)
    filter2.weight.data = torch.tensor([
        [1., 2., 1.],
        [0., 0., 0.],
        [-1., -2., -1.]
    ]).reshape(1, 1, 3, 3).to(device)

    g1 = filter1(input)
    g2 = filter2(input)
    image_gradient = torch.abs(g1) + torch.abs(g2)
    return image_gradient
