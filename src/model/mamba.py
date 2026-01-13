import torch
import torch.nn as nn
from mambapy.mamba2 import Mamba2, Mamba2Config  


class BiMamba(nn.Module):
    def __init__(self, args):
        super().__init__()
        assert args.d_model % args.mamba_d_head == 0, \
            "d_model must be divisible by mamba_d_head"
        
        self.mamba_config = Mamba2Config(
            d_model=args.d_model,            # 
            n_layers=args.mamba_num_blocks,  # number of Mamba layers
            d_head = args.mamba_d_head,      # number of attention heads
            d_conv=args.mamba_d_conv,        # Conv kernel 
        )
        self.d_model = args.d_model
        self.dropout = nn.Dropout(0.1)
        self.forward_mamba = Mamba2(self.mamba_config)
        self.backward_mamba = Mamba2(self.mamba_config)

        self.fc = nn.Linear(args.d_model * 2, args.d_model)
        self.norm = nn.LayerNorm(args.d_model)

    def forward(self, x):
        # x: (B, C, T)
        x = x.permute(0, 2, 1)           # (B, T, C)
        x = self.dropout(x)

        f = self.forward_mamba(x)        # (B, T, C)
        b = torch.flip(x, dims=[1])
        b = self.backward_mamba(b)
        b = torch.flip(b, dims=[1])

        out = torch.cat([f, b], dim=-1)  # (B, T, 2C)
        out = self.fc(out)               # (B, T, C)
        out = self.norm(out)

        return out.permute(0, 2, 1)      # (B, C, T)