import torch
import struct
import numpy as np
import os
import glob
import random
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils
from torchvision import datasets
from PIL import Image
import torch.nn.functional as F

image_size = 128 
num_masks = 164
seed = 42

transform = transforms.Compose([
    transforms.Resize(image_size),      
    transforms.CenterCrop(image_size),  
    transforms.ToTensor(),              
])

class CelebADataset(Dataset):
    def __init__(self, root, transform=None, image_size = image_size, num_masks = num_masks, seed = seed):
        self.root = root     
        random.seed(seed)
     
        seq_dirs = sorted(glob.glob(os.path.join(root, 'train_*')))

  
        self.paths = []
        for seq_dir in seq_dirs:
            pngs = sorted(glob.glob(os.path.join(seq_dir, '*.png')))   
            pngs = random.sample(pngs, 22)
            self.paths.extend(pngs)

  
        self.paths.sort(key=lambda x: (x.split(os.sep)[-2],
                                       int(x.split(os.sep)[-1][:-4])))
        self.transform = transform
        self.num_masks = num_masks
        self.image_size = image_size
        self.total_pixels = image_size * image_size
  
        torch.manual_seed(seed)

        self.masks = (2 * torch.bernoulli(0.5 * torch.ones(num_masks, image_size*image_size)) - 1) / np.sqrt(num_masks)

        self.back_projection = self.masks.t()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        try:
            img = Image.open(img_path).convert('L')
            if self.transform:
                img = self.transform(img)
            
            img = img * 2.0 - 1.0

            img_flat = img.squeeze(0).view(-1)

            m = self.masks @ img_flat
       
            m_bp = self.back_projection @ m
            m = m_bp.view(1, self.image_size, self.image_size)
            

            return img,m
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            
            return torch.zeros(1, self.image_size, self.image_size), torch.zeros(1, self.image_size, self.image_size)

class testDataset(Dataset):
    def __init__(self, root, transform=None, image_size = image_size, num_masks = num_masks, seed = seed):
        self.root = root      
        random.seed(seed)
     
        seq_dirs = sorted(glob.glob(os.path.join(root, 'test_*')))


        self.paths = []
        for seq_dir in seq_dirs:
            pngs = sorted(glob.glob(os.path.join(seq_dir, '*.png')))   
            pngs = random.sample(pngs, 10)
            self.paths.extend(pngs)


        self.paths.sort(key=lambda x: (x.split(os.sep)[-2],
                                       int(x.split(os.sep)[-1][:-4])))
        self.transform = transform
        self.num_masks = num_masks
        self.image_size = image_size
        self.total_pixels = image_size * image_size

        torch.manual_seed(seed)
        self.masks = (2 * torch.bernoulli(0.5 * torch.ones(num_masks, image_size*image_size)) - 1) / np.sqrt(num_masks)#1/-1
        self.back_projection = self.masks.t()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        try:
            img = Image.open(img_path).convert('L')
            if self.transform:
                img = self.transform(img)
            
            img = img * 2.0 - 1.0


            img_flat = img.squeeze(0).view(-1)
            m = self.masks @ img_flat
            m_bp = self.back_projection @ m
            m = m_bp.view(1, self.image_size, self.image_size)
            return img,m
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")

            return torch.zeros(1, self.image_size, self.image_size), torch.zeros(1, self.image_size, self.image_size)
        
def read_idx3_ubyte(path):

    with open(path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 0x00000803
        data = np.frombuffer(f.read(), dtype=np.uint8)
    data = data.reshape(num, rows, cols)
    # 28×28 → PIL
    return [Image.fromarray(arr, mode='L') for arr in data]


class MnistTrainDataset(Dataset):
    def __init__(self,
                 root='/root/FM_SPI/filezilla_fm_spi/MNIST_data/train-images-idx3-ubyte',                 
                 transform=transform,
                 image_size=image_size,
                 num_masks=num_masks,
                 seed=seed):
        self.transform = transform
        self.image_size = image_size
        self.num_masks  = num_masks
        self.total_pixels = image_size * image_size


        self.imgs = read_idx3_ubyte(os.path.join(root, 'train-images.idx3-ubyte'))[:2000]

        torch.manual_seed(seed)
        self.masks = (2 * torch.bernoulli(0.5 * torch.ones(num_masks, image_size*image_size)) - 1) / np.sqrt(num_masks)#1/-1
        self.back_projection = self.masks.t()

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_pil = self.imgs[idx]
        if self.transform:
            img = self.transform(img_pil)   # [1,128,128] 0~1
        img = img * 2.0 - 1.0               # -1~1


        img_flat = img.squeeze(0).view(-1)
        m = self.masks @ img_flat
        m_bp = self.back_projection @ m
        m = m_bp.view(1, self.image_size, self.image_size)

        return img, m


class MnistTestDataset(Dataset):
    def __init__(self,
                 root='/root/FM_SPI/filezilla_fm_spi/MNIST_data/t10k-images-idx3-ubyte',
                 transform=transform,
                 image_size=image_size,
                 num_masks=num_masks,
                 seed=seed):
        self.transform = transform
        self.image_size = image_size
        self.num_masks  = num_masks
        self.total_pixels = image_size * image_size

        self.imgs = read_idx3_ubyte(os.path.join(root, 't10k-images.idx3-ubyte'))[:200]

        torch.manual_seed(seed)
        self.masks = (2 * torch.bernoulli(0.5 * torch.ones(num_masks, image_size*image_size)) - 1) / np.sqrt(num_masks)#1/-1
        self.back_projection = self.masks.t()

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_pil = self.imgs[idx]
        if self.transform:
            img = self.transform(img_pil)
        img = img * 2.0 - 1.0
        img_flat = img.squeeze(0).view(-1)
        m = self.masks @ img_flat
        m_bp = self.back_projection @ m
        m = m_bp.view(1, self.image_size, self.image_size)

        return img, m

