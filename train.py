import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils
import math
import torch.optim as optim
import itertools

from dataset import * 
from model import *

# ---------------- User config  ----------------
train_img_path = "/root/FM_SPI/filezilla_fm_spi/train_PNG"
test_img_path = "/root/FM_SPI/filezilla_fm_spi/test_PNG"

save_dir = "D:/python_code/DDIM_and_flowmatching/filezilla_fm_spi/flowmatch_checkpoints"

os.makedirs(save_dir, exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = '0'


batch_size = 8       
lr = 1e-4            
num_epochs = 800      
image_size = 128      
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
num_workers = 4       
pin_memory = True     
sample_every = 1      
num_sample_images = 52 
base_ch = 128         
num_masks = 164


flow_steps = 50
recon_steps = 8
lambda_rec = 10.0


img_channels = 1 
meas_channels = 1    
input_channels = img_channels + meas_channels
output_channels = 1
head_dim = 32         
window_size = 8


use_uncertainty = True       
uncertainty_weight = 2.0     
stage_switch_epoch = 200     

# ---------------- helper: save sample grid ----------------
def save_samples(generated, ground_truth, epoch):
    B = generated.size(0)
    gen = (generated.clamp(-1, 1) + 1) / 2
    gt = (ground_truth.clamp(-1, 1) + 1) / 2
    side_by_side = torch.cat([gt, gen], dim=1).view(B * 2, 1, image_size, image_size)
    nrow = 2
    grid = utils.make_grid(side_by_side, nrow=nrow, padding=2, pad_value=1)
    os.makedirs(save_dir, exist_ok=True)
    filename = os.path.join(save_dir, f"sample_epoch_{epoch:03d}.png")
    utils.save_image(grid, filename)
    print(f"[saved sample] {filename}")

# ---------------- sampling function ----------------
@torch.no_grad()
def sample_flow(model, m, n_samples=num_sample_images, steps=50, device=device, use_uncertainty=False, current_stage='step1'):
 
    model.eval()
    x = torch.randn(n_samples, img_channels, image_size, image_size, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n_samples,), float(i) / steps, device=device, dtype=torch.float32)
        output = model(torch.cat([x, m], dim=1), t)
        
     
        if use_uncertainty and isinstance(output, (list, tuple)):
            u = output[0]  
        else:
            u = output
        x = x + u * dt
    
    model.train() if not isinstance(model, EnhancedUNet_two) else model.train()
    return x.clamp(-1,1)

def compute_psnr(img1, img2):
    with torch.no_grad():
        img1 = (img1.clamp(-1, 1) + 1.0) / 2.0
        img2 = (img2.clamp(-1, 1) + 1.0) / 2.0
        mse = torch.mean((img1 - img2) ** 2, dim=[1, 2, 3])
        psnr = -10.0 * torch.log10(mse + 1e-10)
        return psnr.mean().item()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_dataset = CelebADataset(root=train_img_path, transform=transform)
    test_dataset = testDataset(root=test_img_path, transform=transform)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=pin_memory, 
        persistent_workers=True
    )
    test_loader = DataLoader(test_dataset, batch_size=num_sample_images, shuffle=False)
    test_iter = itertools.cycle(test_loader)
    print("Data loading successful")

    # ---------------- Model Setup ----------------

    model = EnhancedUNet(
        in_ch=input_channels, 
        out_ch=output_channels, 
        base_ch=base_ch, 
        time_emb_dim=512, 
        num_res_blocks=2,
        use_cs_block=True,      
        head_dim=head_dim,            
        window_size=window_size,         
        drop_path=0.0,          
    )
    model = model.to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for training!")
        model = nn.DataParallel(model) 
    
    mse = nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.8)


    start_epoch = 0
    Best_PSNR = 0.0
    current_stage = 'step1'  
    is_two_model = False     
    
    resume_path = os.path.join(save_dir, "ckpt_last.pt")
    if os.path.isfile(resume_path):
        print(f"[Resume] Loading {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)

    
        start_epoch = ckpt["epoch"] + 1
        Best_PSNR = ckpt.get("best_psnr", 0.0)
        current_stage = ckpt.get("stage", 'step1')
        is_two_model = ckpt.get("is_two_model", False)
        
        print(f"[Resume] Epoch {start_epoch}, Best PSNR {Best_PSNR:.4f}, Stage {current_stage}")
        
   
        if is_two_model and current_stage == 'step2':

            print("[Resume] Reconstructing EnhancedUNet_two for Step2...")

            step1_weight_path = os.path.join(save_dir, "ckpt_step1_final.pt")
            if not os.path.exists(step1_weight_path):
   
                step1_weight_path = resume_path
            
            model = EnhancedUNet_two(
                in_ch=input_channels, 
                out_ch=output_channels, 
                base_ch=base_ch, 
                time_emb_dim=512, 
                num_res_blocks=2,
                use_cs_block=True,
                head_dim=head_dim,
                window_size=window_size,
                drop_path=0.0,
                pre_train_step1=step1_weight_path
            ).to(device)
            
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
            
        
            optimizer = torch.optim.Adam(model.model_U.parameters(), lr=lr)
        
  
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except:
            print("[Resume] Optimizer state mismatch, using fresh optimizer")

    print("Model loading successful")
    print(f"Starting training with uncertainty={use_uncertainty}, Stage={current_stage}")

    # ---------------- training loop ----------------
    total_flow_loss = 0.0
    total_rec_loss = 0.0
    step_count = 0
    global_step = 0

    for epoch in range(start_epoch, num_epochs):

        if use_uncertainty and epoch >= stage_switch_epoch and current_stage == 'step1':
            print(f"\n[Stage Switch] Epoch {epoch}: Switching from STEP1 to STEP2")
            print("[Stage Switch] Building EnhancedUNet_two with frozen uncertainty network...")
            
   
            step1_final_path = os.path.join(save_dir, "ckpt_step1_final.pt")
            state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state_dict, step1_final_path)
            print(f"[Stage Switch] Step1 weights saved to {step1_final_path}")
            
       
            model = EnhancedUNet_two(
                in_ch=input_channels, 
                out_ch=output_channels, 
                base_ch=base_ch, 
                time_emb_dim=512, 
                num_res_blocks=2,
                use_cs_block=True,
                head_dim=head_dim,
                window_size=window_size,
                drop_path=0.0,
                pre_train_step1=step1_final_path
            ).to(device)
            
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
            
            optimizer = torch.optim.Adam(model.model_U.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.8)
            
            current_stage = 'step2'
            is_two_model = True
            print("[Stage Switch] Now in STEP2: model_var frozen, model_U trainable")
            print(f"[Stage Switch] Trainable parameters: {sum(p.numel() for p in model.model_U.parameters() if p.requires_grad)}")
        
     
        if isinstance(model, EnhancedUNet_two):
            model.train()  
        else:
            model.train()
            
        for i, batch_data in enumerate(train_loader):
            img, m = batch_data
            x_1 = img.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            B = img.shape[0]

         
            x_0 = torch.randn_like(x_1)
            t = torch.rand(B, device=device, dtype=torch.float32)
            t_broadcast = t.view(B, 1, 1, 1)
            x_t = t_broadcast * x_1 + (1.0 - t_broadcast) * x_0

        
            model_input = torch.cat([x_t, m], dim=1) 
            u_target = (x_1 - x_0).detach()

            optimizer.zero_grad()

          
            output = model(model_input, t)

   
            if use_uncertainty and isinstance(output, (list, tuple)):
                pred = output[0]
                log_var = output[1] 

          
                if current_stage == 'step1':
              
                    loss_flow = mse(pred, u_target)

                    xk = x_0
                    dt = 1.0 / float(recon_steps)

                    with torch.no_grad():
                        for k in range(recon_steps - 1):
                            tk = torch.full((B,), k / recon_steps, device=device)
                            uk_output = model(torch.cat([xk, m], dim=1), tk)
                            uk = uk_output[0] if isinstance(uk_output, (list, tuple)) else uk_output
                            xk = xk + uk * dt

                    tk = torch.full((B,), (recon_steps - 1) / recon_steps, device=device)
                    uk_output = model(torch.cat([xk, m], dim=1), tk)
                    uk = uk_output[0]
                    log_var_rec = uk_output[1] if isinstance(uk_output, (list, tuple)) else None
                    
                    x_pred = xk + uk * dt

                    s_rec = torch.exp(-log_var_rec)
                    x_pred_ = torch.mul(x_pred, s_rec)
                    x_1_ = torch.mul(x_1, s_rec)

                    loss_rec = mse(x_pred_, x_1_) + uncertainty_weight * torch.mean(log_var_rec)
                    
                    if global_step % 100 == 0: 
                        with torch.no_grad():
                            mean_logvar = log_var_rec.mean().item()
                            min_logvar  = log_var_rec.min().item()
                            max_logvar  = log_var_rec.max().item()
                            print(f"  [log_var] mean: {mean_logvar:.4f}, min: {min_logvar:.4f}, max: {max_logvar:.4f}")

                    loss = loss_flow + lambda_rec * loss_rec
                
     
                elif current_stage == 'step2':
               
                    loss_flow = mse(pred, u_target)

                    xk = x_0
                    dt = 1.0 / float(recon_steps)

                    with torch.no_grad():
                        for k in range(recon_steps - 1):
                            tk = torch.full((B,), k / recon_steps, device=device)
                
                            uk_output = model(torch.cat([xk, m], dim=1), tk)
                            uk = uk_output[0] if isinstance(uk_output, (list, tuple)) else uk_output
                            xk = xk + uk * dt

                    tk = torch.full((B,), (recon_steps - 1) / recon_steps, device=device)
                    uk_output = model(torch.cat([xk, m], dim=1), tk)
                    uk = uk_output[0]
                    log_var_rec = uk_output[1] if isinstance(uk_output, (list, tuple)) else None
                    
                    x_pred = xk + uk * dt
                    
        
                    b, c, h, w = log_var_rec.shape
                    s1 = log_var_rec.view(b, c, -1)
                    pmin = torch.min(s1, dim=-1)[0].unsqueeze(dim=-1).unsqueeze(dim=-1)
                    s = log_var_rec - pmin + 1  
                    
                    x_pred_ = torch.mul(x_pred, s)
                    x_1_ = torch.mul(x_1, s)
                    loss_rec = mse(x_pred_, x_1_)  
                    
                    loss = loss_flow + lambda_rec * loss_rec
            else:

                pred = output
                loss_flow = mse(pred, u_target)

                xk = x_0
                dt = 1.0 / float(recon_steps)

                with torch.no_grad():
                    for k in range(recon_steps - 1):
                        tk = torch.full((B,), k / recon_steps, device=device)
                        uk = model(torch.cat([xk, m], dim=1), tk)
                        if isinstance(uk, (list, tuple)):
                            uk = uk[0]
                        xk = xk + uk * dt

                tk = torch.full((B,), (recon_steps - 1) / recon_steps, device=device)
                uk = model(torch.cat([xk, m], dim=1), tk)
                if isinstance(uk, (list, tuple)):
                    uk = uk[0]
                x_pred = xk + uk * dt
                loss_rec = mse(x_pred, x_1)
                
                loss = loss_flow + lambda_rec * loss_rec

        
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

         
            total_flow_loss += loss_flow.item()
            total_rec_loss += loss_rec.item()
            step_count += 1
            global_step += 1
            
            if global_step % 100 == 0:
                avg_flow = total_flow_loss / step_count
                avg_rec = total_rec_loss / step_count
                print(f"Epoch {epoch:03d} Step {global_step:06d} | "
                      f"Stage: {current_stage} | "
                      f"Flow: {avg_flow:.6f} | Rec: {avg_rec:.6f}")
                
                total_flow_loss = 0.0
                total_rec_loss = 0.0
                step_count = 0

        scheduler.step()
        
        # ---------------- Validation / Sampling ----------------
        if epoch % sample_every == 0:
            test_img, test_meas = next(iter(test_iter))
            test_meas = test_meas.to(device)
            test_img = test_img.to(device)
            
            if test_meas.shape[1] != meas_channels:
                test_meas = test_meas[:, :meas_channels, :, :]

            samples = sample_flow(model, m=test_meas, steps=flow_steps, 
                                  device=device, use_uncertainty=use_uncertainty,
                                  current_stage=current_stage)
            
            avg_psnr = compute_psnr(samples, test_img)
            print(f"[Epoch {epoch:03d}] Sampling Finished. Average PSNR: {avg_psnr:.4f} dB")
            save_samples(samples, test_img, epoch)

        # ---------------- Save Model ----------------
        if isinstance(model, nn.DataParallel):
            if isinstance(model.module, EnhancedUNet_two):
                state_dict = model.module.state_dict()
            else:
                state_dict = model.module.state_dict()
        else:
            state_dict = model.state_dict()
            
        ckpt = {
            "model_state_dict": state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "best_psnr": Best_PSNR,
            "stage": current_stage,
            "is_two_model": is_two_model,
            "use_uncertainty": use_uncertainty
        }
        torch.save(ckpt, os.path.join(save_dir, "ckpt_last.pt"))

        if avg_psnr > Best_PSNR:
            Best_PSNR = avg_psnr
            torch.save(ckpt, os.path.join(save_dir, "ckpt_best.pt"))
            print(f"[Saved BEST] Epoch {epoch}, PSNR {Best_PSNR:.4f}")

    print("Training finished.")

if __name__ == '__main__':
     main()