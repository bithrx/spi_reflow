import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from blocks import *

sample_rate = 0.01
img_size = 128
num_masks = 11

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = torch.exp(torch.arange(half, device=device) * -(math.log(10000) / (half - 1)))
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        )
        self.time_emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        )
        self.residual_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        residual = self.residual_conv(x)
        h = self.conv1(x)
        t_emb = self.time_emb_proj(t_emb)
        h = h + t_emb[:, :, None, None]
        h = self.conv2(h)
        return h + residual


class CS_AttentionBlock(nn.Module):
    def __init__(self, in_channels, head_dim=32, window_size=8, drop_path=0.0, H=16, W=16, type='W'):
        super().__init__()

        self.conv_dim = in_channels // 2
        self.trans_dim = in_channels - self.conv_dim
        
        self.cs_block = CS_Block(
            conv_dim=self.conv_dim,
            trans_dim=self.trans_dim,
            head_dim=head_dim,
            window_size=window_size,
            drop_path=drop_path,
            H=H,
            W=W,
            type=type,
            input_resolution=min(H, W)
        )

    def forward(self, x):
   
        return self.cs_block(x)


class SelfAttention2D(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, in_channels)
        self.qkv = nn.Conv2d(in_channels, in_channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.view(B, self.num_heads, C // self.num_heads, H * W)
        k = k.view(B, self.num_heads, C // self.num_heads, H * W)
        v = v.view(B, self.num_heads, C // self.num_heads, H * W)
        attn = torch.softmax(torch.matmul(q.transpose(-2, -1), k) / math.sqrt(C // self.num_heads), dim=-1)
        out = torch.matmul(attn, v.transpose(-2, -1)).transpose(-2, -1)
        out = out.contiguous().view(B, C, H, W)
        out = self.proj_out(out)
        return x + out

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, num_blocks=2, downsample=True, 
                 use_attention=False, use_cs_block=False,
                 head_dim=32, window_size=8, drop_path=0.0, H=16, W=16):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(in_ch if i == 0 else out_ch, out_ch, time_emb_dim)
            for i in range(num_blocks)
        ])
        
  
        if use_cs_block:
        
            self.attn = nn.ModuleList([
                CS_AttentionBlock(out_ch, head_dim, window_size, drop_path, H, W, type='W' if not i%2 else 'SW')
                for i in range(2)  
            ])
        elif use_attention:
            self.attn = SelfAttention2D(out_ch)
        else:
            self.attn = nn.Identity()
        self.use_cs_block = use_cs_block    
        self.downsample = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1) if downsample else nn.Identity()

    def forward(self, x, t_emb):
        skips = []
        for block in self.blocks:
            x = block(x, t_emb)
            skips.append(x)
        if self.use_cs_block:
            for attn_block in self.attn:
                x = attn_block(x)
        else:
            x = self.attn(x)
        x = self.downsample(x)
        return x, skips


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, num_blocks=2, upsample=True,
                 use_attention=False, use_cs_block=False,
                 head_dim=32, window_size=8, drop_path=0.0, H=16, W=16):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1) if upsample else nn.Identity()
        self.blocks = nn.ModuleList([
            ResidualBlock(in_ch + out_ch, out_ch, time_emb_dim)
            for _ in range(num_blocks)
        ])
        
        if use_cs_block:
            self.attn = nn.ModuleList([
                CS_AttentionBlock(out_ch, head_dim, window_size, drop_path, H, W, type='W' if not i%2 else 'SW')
                for i in range(2)
            ])
        elif use_attention:
            self.attn = SelfAttention2D(out_ch)
        else:
            self.attn = nn.Identity()

        self.use_cs_block = use_cs_block

    def forward(self, x, skips, t_emb):
        x = self.upsample(x)
        for block in self.blocks:
            if skips:
                x = torch.cat([x, skips.pop()], dim=1)
            x = block(x, t_emb)

        if self.use_cs_block:
            for attn_block in self.attn:
                x = attn_block(x)
        else:
            x = self.attn(x)
        return x


class MidBlock(nn.Module):
    def __init__(self, channels, time_emb_dim, num_blocks=2,
                 use_cs_block=False, head_dim=32, window_size=8, drop_path=0.0, H=8, W=8):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(channels, channels, time_emb_dim)
            for _ in range(num_blocks)
        ])
        
        if use_cs_block:
            self.attn = nn.ModuleList([
                CS_AttentionBlock(channels, head_dim, window_size, drop_path, H, W, type='W' if not i%2 else 'SW')
                for i in range(2)
            ])
        else:
            self.attn = SelfAttention2D(channels)

        self.use_cs_block = use_cs_block

    def forward(self, x, t_emb):
        for block in self.blocks:
            x = block(x, t_emb)
        
        if self.use_cs_block:
            for attn_block in self.attn:
                x = attn_block(x)
        else:
            x = self.attn(x)
        return x


class EnhancedUNet(nn.Module):
    
    def __init__(self, in_ch=2, out_ch=1, base_ch=128, time_emb_dim=512, num_res_blocks=2,
                 use_cs_block=False, head_dim=32, window_size=8, drop_path=0.0):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_ch),
            nn.Linear(base_ch, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

        self.init_conv = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)

        # Encoder
        self.down1 = DownBlock(base_ch, base_ch, time_emb_dim, num_res_blocks, 
                               downsample=False, use_cs_block=False)
        self.down2 = DownBlock(base_ch, base_ch * 2, time_emb_dim, num_res_blocks, 
                               use_cs_block=False)
        self.down3 = DownBlock(base_ch * 2, base_ch * 4, time_emb_dim, num_res_blocks, 
                               use_cs_block=False)
        self.down4 = DownBlock(base_ch * 4, base_ch * 8, time_emb_dim, num_res_blocks, 
                               downsample=True, 
                               use_attention=not use_cs_block,
                               use_cs_block=use_cs_block,
                               head_dim=head_dim, window_size=window_size, drop_path=drop_path,
                               H=32, W=32)

        # Bottleneck
        self.mid = MidBlock(base_ch * 8, time_emb_dim, num_res_blocks * 2,
                            use_cs_block=use_cs_block,
                            head_dim=head_dim, window_size=window_size, drop_path=drop_path,
                            H=16, W=16)

        # Decoder
        self.up4 = UpBlock(base_ch * 8, base_ch * 4, time_emb_dim, num_res_blocks,
                           upsample=True,
                           use_attention=not use_cs_block,
                           use_cs_block=use_cs_block,
                           head_dim=head_dim, window_size=window_size, drop_path=drop_path,
                           H=32, W=32)
        self.up3 = UpBlock(base_ch * 4, base_ch * 2, time_emb_dim, num_res_blocks, 
                           upsample=True, use_cs_block=False)
        self.up2 = UpBlock(base_ch * 2, base_ch, time_emb_dim, num_res_blocks, 
                           upsample=True, use_cs_block=False)
        self.up1 = UpBlock(base_ch, base_ch, time_emb_dim, num_res_blocks, 
                           upsample=False, use_cs_block=False)
        
  
        self.final = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, out_ch, kernel_size=3, padding=1)
        )
        
    
        self.var_conv = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(base_ch, out_ch, kernel_size=3, padding=1),
            nn.ELU()
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        x = self.init_conv(x)
        
        # Encoder
        skips = []
        x, s1 = self.down1(x, t_emb); skips.extend(s1)
        x, s2 = self.down2(x, t_emb); skips.extend(s2)
        x, s3 = self.down3(x, t_emb); skips.extend(s3)
        x, s4 = self.down4(x, t_emb); skips.extend(s4)
        
        # Bottleneck
        x = self.mid(x, t_emb)
        
        # Decoder
        x = self.up4(x, skips, t_emb)
        x = self.up3(x, skips, t_emb)
        x = self.up2(x, skips, t_emb)
        x = self.up1(x, skips, t_emb)

   
        pred = self.final(x)      
        log_var = self.var_conv(x)  
        
        return [pred, log_var]


class EnhancedUNet_two(nn.Module):

    def __init__(self, in_ch=2, out_ch=1, base_ch=128, time_emb_dim=512, num_res_blocks=2,
                 use_cs_block=False, head_dim=32, window_size=8, drop_path=0.0,
                 pre_train_step1=None): 
        super().__init__()
        
        self.model_var = EnhancedUNet(in_ch, out_ch, base_ch, time_emb_dim, num_res_blocks,
                                      use_cs_block, head_dim, window_size, drop_path)
        self.model_U = EnhancedUNet(in_ch, out_ch, base_ch, time_emb_dim, num_res_blocks,
                                    use_cs_block, head_dim, window_size, drop_path)
        
     
        if pre_train_step1 is not None:
            state_dict = torch.load(pre_train_step1, map_location='cpu')
            self.model_var.load_state_dict(state_dict, strict=True)
            self.model_U.load_state_dict(state_dict, strict=True)
            print(f"[EnhancedUNet_two] Loaded Step1 weights from {pre_train_step1}")

    def forward(self, x, t):

        with torch.no_grad():
            output_var = self.model_var(x, t)  # [pred_var, log_var]
        
    
        output_U = self.model_U(x, t)  # [pred_U, log_var_U]
        
   
        pred = output_U[0]          
        log_var = output_var[1]     
        
        return [pred, log_var]

    def load_state_dict(self, state_dict, strict=True):
        
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                  
                    if name.find('final') == -1 and name.find('var_conv') == -1:
                        raise RuntimeError(f'While copying {name}, '
                                         f'dimensions in model {own_state[name].size()} vs '
                                         f'dimensions in checkpoint {param.size()}')
            elif strict:
                if name.find('final') == -1 and name.find('var_conv') == -1:
                    raise KeyError(f'unexpected key "{name}" in state_dict')
                
    def train(self, mode=True):


        self.training = mode

        self.model_U.train(mode)

        self.model_var.eval()

        return self

    

    def eval(self):

        return self.train(False)
