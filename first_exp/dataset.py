import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from scipy.misc import imread, imresize

# 假设 args 是一个全局可用的对象，或者通过参数传递
# from args import args

class FusionDataset(Dataset):
    def __init__(self, ir_paths, vi_paths, height, width):
        self.ir_paths = ir_paths
        self.vi_paths = vi_paths
        self.height = height
        self.width = width
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]) # 图像归一化到 [-1, 1]
        ])

    def __len__(self):
        return min(len(self.ir_paths), len(self.vi_paths))

    def __getitem__(self, idx):
        ir_image = self._get_image(self.ir_paths[idx], self.height, self.width, mode='L')
        vi_image = self._get_image(self.vi_paths[idx], self.height, self.width, mode='L')

        # 将numpy数组转换为PIL Image，以便使用transforms
        ir_image = Image.fromarray(ir_image)
        vi_image = Image.fromarray(vi_image)

        ir_image = self.transform(ir_image)
        vi_image = self.transform(vi_image)

        return ir_image, vi_image

    def _get_image(self, path, height, width, mode='L'):
        # 考虑到scipy.misc.imread和imresize在未来版本中可能被移除或行为改变
        # 可以考虑使用Pillow或OpenCV代替
        if mode == 'L':
            image = imread(path, mode=mode)
        elif mode == 'RGB':
            image = np.array(Image.open(path).convert('RGB'))
        else:
            raise ValueError("Unsupported mode: " + mode)

        if height is not None and width is not None:
            image = imresize(image, [height, width], interp='nearest')

        return image