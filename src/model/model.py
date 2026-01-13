import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mambapy.mamba2 import Mamba2, Mamba2Config  


try:
    # Newer fairseq versions don't expose submodules on the top-level package
    # attribute (i.e., `fairseq.checkpoint_utils`). Import directly instead.
    from fairseq import checkpoint_utils as fs_checkpoint_utils
except Exception:
    try:
        # Older style import path
        import fairseq.checkpoint_utils as fs_checkpoint_utils
    except Exception:
        fs_checkpoint_utils = None


class DownsamplingModule(nn.Module):
    """
    Temporal downsampling module that reduces time dimension by factor of 2.
    Downsamples from T ms to 2*T ms using max pooling and convolution.
    
    Args:
        channels (int): Number of input/output channels
    """
    def __init__(self, channels):
        super(DownsamplingModule, self).__init__()
        # Max pooling layer: kernel size 2, stride 2 (reduces time by 2x)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        # 1x1 convolution for feature transformation
        self.conv = nn.Conv1d(in_channels=channels, 
                              out_channels=channels, 
                              kernel_size=1)
        # ReLU activation function
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Forward pass through downsampling module.
        
        Args:
            x (Tensor): Input tensor of shape (batch, channels, time)
        
        Returns:
            Tensor: Downsampled output of shape (batch, channels, time//2)
        """
        # Apply max pooling to reduce temporal dimension
        x = self.pool(x)
        # Apply 1x1 convolution for feature transformation
        x = self.conv(x)
        # Apply ReLU activation
        x = self.relu(x)
        return x


class SSLModel(nn.Module):
    def __init__(self,device, ssl_ckpt):
        super(SSLModel, self,).__init__()
        
        cp_path = ssl_ckpt
        print("Loading SSL model from:", cp_path)
        if fs_checkpoint_utils is None:
            raise ImportError(
                "fairseq.checkpoint_utils is not available. Please ensure a compatible fairseq "
                "version is installed. Try installing the bundled fairseq (pip install -e ./fairseq)."
            )
        model, cfg, task = fs_checkpoint_utils.load_model_ensemble_and_task([cp_path])
        self.model = model[0]
        self.device=device
        self.out_dim = 1024
        return

    def extract_feat(self, input_data):
        
        # put the model to GPU if it not there
        if next(self.model.parameters()).device != input_data.device \
           or next(self.model.parameters()).dtype != input_data.dtype:
            self.model.to(input_data.device, dtype=input_data.dtype)
            self.model.train()

        
        if True:
            # input should be in shape (batch, length)
            if input_data.ndim == 3:
                input_tmp = input_data[:, :, 0]
            else:
                input_tmp = input_data
                
            # [batch, length, dim]
            emb = self.model(input_tmp, mask=False, features_only=True)['x']
        return emb



class AttentionPooling(nn.Module):
    """
    Use a context vector (B, C) to compute attention weights over time
    and re-weight input features (B, C, T). Returns re-weighted (B, C, T).
    """
    def __init__(self):
        super().__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, context):
        # x: (B, C, T), context: (B, C)
        C = x.size(1)
        # compute compatibility scores: (B, T)
        scores = torch.einsum('bdt,bd->bt', x, context) / math.sqrt(max(1, C))
        attn = self.softmax(scores)  # B, T
        # reweight temporal frames
        x = x * attn.unsqueeze(1)  # B, C, T
        return x

class BiMamba(nn.Module):
    def __init__(self, args):
        super().__init__()
        assert args.d_model % args.mamba_d_head == 0, \
            "d_model must be divisible by mamba_d_head"
        
        self.mamba_config = Mamba2Config(
            d_model=args.d_model,            # 
            n_layers=args.mamba_num_blocks,  # number of Mamba layers
            d_head = args.mamba_d_head,      # number of attention heads
            d_conv=args.mamba_d_conv,        # Conv kernel size
        )
        self.d_model = args.d_model
        self.dropout = nn.Dropout(args.dropout)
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


class MixBiMamba(nn.Module):
    """
    Main model class combining SSL feature extraction and temporal downsampling.
    Extracts SSL features and progressively downsamples temporal dimension.
    """
    def __init__(self, args):
        """
        Initialize the model with SSL and downsampling components.
        
        Args:
            args: Configuration object containing:
                - ssl_ckpt: Path to SSL model checkpoint
        """
        super().__init__()

        # ensure device available (use args.device if provided)
        self.device = getattr(args, "device", torch.device("cpu"))
        self.freeze_ssl = getattr(args, "freeze_ssl", True)
        self.ssl_model = SSLModel(args.device, args.ssl_ckpt).to(self.device)
        self.ssl_dim = self.ssl_model.out_dim        # 1024
        self.d_model = args.d_model                  # 256

        if self.freeze_ssl:
            self.ssl_model.eval()
            for p in self.ssl_model.parameters():
                p.requires_grad = False
        else:
            self.ssl_model.train()
            for p in self.ssl_model.parameters():
                p.requires_grad = True

        self.in_proj = nn.Conv1d(self.ssl_dim, self.d_model, kernel_size=1)

        # downsampling
        self.downsample = DownsamplingModule(self.d_model)

        # shared BiMamba encoder
        self.bimamba = BiMamba(args)

        num_classes = args.num_classes

        # frame-wise classifiers
        self.fc_L1 = nn.Linear(self.d_model, num_classes)
        self.fc_L2 = nn.Linear(self.d_model, num_classes)
        self.fc_L3 = nn.Linear(self.d_model, num_classes)

        # utterance-level classifier
        self.fc_utt = nn.Linear(self.d_model, num_classes)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        

    def frame_classifier(self, feat_map, fc):
        # feat_map: (B, C, T)
        feat_btC = feat_map.permute(0, 2, 1)     # (B, T, C)
        logits = fc(feat_btC)                    # (B, T, num_classes)
        return logits

    def forward(self, x):
        """
        Forward pass through the model.
        Extracts SSL features and applies progressive downsampling.
        
        Args:
            x (Tensor): Input audio of shape (batch, length, 1)
        
        Returns:
            Tensor: Downsampled features after 3 downsample stages
                    Final temporal resolution: 160ms (from 20ms -> 40ms -> 80ms -> 160ms)
        """
        # Extract SSL features: shape (batch, time, 1024) at 20ms frame rate
        x_ssl_feat = self.ssl_model.extract_feat(x.squeeze(-1))   # (B, T, 1024)
        x = x_ssl_feat.transpose(1, 2)                            # (B, 1024, T)

        # Project to model dimension
        x = self.in_proj(x)                                  # (B, 256, T)

        # 20ms → 40ms
        x = self.downsample(x)

        # 40ms → 80ms
        x_L1 = self.downsample(x)                             # (B, 256, T1)
        feat_L1 = self.bimamba(x_L1)
        logits_L1 = self.frame_classifier(feat_L1, self.fc_L1)

        # 80ms → 160ms
        x_L2 = self.downsample(x_L1)
        feat_L2 = self.bimamba(x_L2)
        logits_L2 = self.frame_classifier(feat_L2, self.fc_L2)

        # 160ms → 320ms
        x_L3 = self.downsample(x_L2)
        feat_L3 = self.bimamba(x_L3)
        logits_L3 = self.frame_classifier(feat_L3, self.fc_L3)

        # utterance-level (from deepest layer)
        utt_feat = self.global_pool(feat_L3).squeeze(-1)     # (B, C)
        logits_utt = self.fc_utt(utt_feat)

        return {
            "logits_80ms": logits_L1,     # (B, T1, num_classes)
            "logits_160ms": logits_L2,    # (B, T2, num_classes)
            "logits_320ms": logits_L3,    # (B, T3, num_classes)
            "logits_utt": logits_utt      # (B, num_classes)
        }