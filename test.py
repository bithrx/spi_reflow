import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import numpy as np
import time  
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import EnhancedUNet, EnhancedUNet_two


test_img_path = r"D:\phD_work\python_code\flowmatching\reflow_code_github\construction_figures"
checkpoint_path = r"D:\phD_work\python_code\flowmatching\20260301_code_v04\flowmatch_checkpoints\4%_tivid_24db\ckpt_best.pt"
save_results_dir = r"D:\phD_work\python_code\flowmatching\reflow_code_github\4"

os.makedirs(save_results_dir, exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = '0'


batch_size = 1
image_size = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_workers = 2
pin_memory = True


base_ch = 128
num_masks = 1639
img_channels = 1
meas_channels = 1
input_channels = img_channels + meas_channels
output_channels = 1
head_dim = 32
window_size = 8


flow_steps = 50


use_uncertainty = True



transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
])

class TestDataset(Dataset):
    def __init__(self, root, transform=None, image_size=image_size, num_masks=num_masks, seed=42):
        self.root = root
        self.paths = []
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            self.paths.extend(glob.glob(os.path.join(root, '**', ext), recursive=True))
        
        self.paths = sorted(self.paths)
        print(f"Found {len(self.paths)} test images")
        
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
            original_size = img.size
            
            if self.transform:
                img = self.transform(img)
            
            img = img * 2.0 - 1.0

            img_flat = img.squeeze(0).view(-1)
            m = self.masks @ img_flat
            m_bp = self.back_projection @ m
            m = m_bp.view(1, self.image_size, self.image_size)

            return img, m, img_path, original_size
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros(1, self.image_size, self.image_size), \
                   torch.zeros(1, self.image_size, self.image_size), \
                   img_path, (image_size, image_size)



@torch.no_grad()
def sample_flow(model, m, steps=50, device=device):
    model.eval()
    n_samples = m.shape[0]
    x = torch.randn(n_samples, img_channels, image_size, image_size, device=device)
    dt = 1.0 / steps
    
    for i in range(steps):
        t = torch.full((n_samples,), float(i) / steps, device=device, dtype=torch.float32)
        output = model(torch.cat([x, m], dim=1), t)
        
        if isinstance(output, (list, tuple)):
            u = output[0]
        else:
            u = output
        x = x + u * dt
    
    return x.clamp(-1, 1)


def compute_psnr_ssim(img1, img2):
    with torch.no_grad():
        img1 = (img1.clamp(-1, 1) + 1.0) / 2.0
        img2 = (img2.clamp(-1, 1) + 1.0) / 2.0
        
        mse = torch.mean((img1 - img2) ** 2)
        psnr = -10.0 * torch.log10(mse + 1e-10)
        
        ssim_val = compute_ssim_simple(img1, img2)
        
        return psnr.item(), ssim_val


def compute_ssim_simple(img1, img2, window_size=11, sigma=1.5):
    img1 = img1.unsqueeze(0) if img1.dim() == 3 else img1
    img2 = img2.unsqueeze(0) if img2.dim() == 3 else img2
    
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=window_size//2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(img1 ** 2, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 ** 2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=window_size//2) - mu1_mu2
    
    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    is_two_model = ckpt.get('is_two_model', False)
    current_stage = ckpt.get('stage', 'step2')
    
    print(f"Loading model: is_two_model={is_two_model}, stage={current_stage}")
    
    if is_two_model or current_stage == 'step2':
        model = EnhancedUNet_two(
            in_ch=input_channels,
            out_ch=output_channels,
            base_ch=base_ch,
            time_emb_dim=512,
            num_res_blocks=2,
            use_cs_block=True,
            head_dim=head_dim,
            window_size=window_size,
            drop_path=0.0
        ).to(device)
        
        model_state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(model_state, strict=False)
        print("Loaded EnhancedUNet_two model")
        
    else:
        model = EnhancedUNet(
            in_ch=input_channels,
            out_ch=output_channels,
            base_ch=base_ch,
            time_emb_dim=512,
            num_res_blocks=2,
            use_cs_block=True,
            head_dim=head_dim,
            window_size=window_size,
            drop_path=0.0
        ).to(device)
        
        model_state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(model_state, strict=True)
        print("Loaded EnhancedUNet model")
    
    model.eval()
    return model


def main():
    print(f"Using device: {device}")
    
  
    test_dataset = TestDataset(root=test_img_path, transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    print(f"Test dataset size: {len(test_dataset)}")
    
 
    model = load_model(checkpoint_path, device)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    

    all_psnr = []
    all_ssim = []
    all_infer_time = []  
    
    print("\nStarting testing...")
    
    for i, batch_data in enumerate(tqdm(test_loader)):
        img, meas, img_paths, original_sizes = batch_data
        img = img.to(device)
        meas = meas.to(device)
        
        img_path = img_paths[0] if isinstance(img_paths, (list, tuple)) else img_paths
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None  
        start_time = time.time()
        
        with torch.no_grad():
            reconstructed = sample_flow(model, m=meas, steps=flow_steps, device=device)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None  
        infer_time = time.time() - start_time  
        # ============================================================
        
      
        psnr, ssim = compute_psnr_ssim(img[0].cpu(), reconstructed[0].cpu())
        all_psnr.append(psnr)
        all_ssim.append(ssim)
        all_infer_time.append(infer_time)  
        
   
        recon_img = (reconstructed[0].cpu() + 1) / 2
        recon_pil = transforms.ToPILImage()(recon_img)
        
      
        infer_time_ms = infer_time * 1000  # 转为毫秒
        save_filename = f"{img_name}_PSNR_{psnr:.2f}_SSIM_{ssim:.4f}_Time_{infer_time_ms:.2f}ms.png"
        save_path = os.path.join(save_results_dir, save_filename)
        recon_pil.save(save_path)
        
       
        if (i + 1) % 10 == 0:
            avg_psnr = np.mean(all_psnr[-10:])
            avg_ssim = np.mean(all_ssim[-10:])
            avg_time = np.mean(all_infer_time[-10:]) * 1000  # ms
            print(f"Processed {i+1}/{len(test_dataset)} | "
                  f"Recent PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f} | "
                  f"Time: {avg_time:.2f} ms/img")
    
   
    avg_psnr = np.mean(all_psnr)
    avg_ssim = np.mean(all_ssim)
    std_psnr = np.std(all_psnr)
    std_ssim = np.std(all_ssim)
    
    
    avg_infer_time = np.mean(all_infer_time) * 1000 
    std_infer_time = np.std(all_infer_time) * 1000
    total_time = np.sum(all_infer_time)
    
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    print(f"Total test images: {len(test_dataset)}")
    print(f"Average PSNR: {avg_psnr:.4f} ± {std_psnr:.4f} dB")
    print(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}")
    print("-"*60)
    print(f"Average Inference Time: {avg_infer_time:.2f} ± {std_infer_time:.2f} ms/img")
    print(f"Total Inference Time: {total_time:.2f} s ({total_time/60:.2f} min)")
    print(f"FPS: {len(test_dataset)/total_time:.2f}")
    print("="*60)
    
    print(f"\nReconstructed images saved to: {save_results_dir}")
    print("Testing completed!")


if __name__ == '__main__':
    main()