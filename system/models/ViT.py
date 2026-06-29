"""model.py - Model and module class for ViT.
   They are built to mirror those in the official Jax implementation.
"""

from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F

# from system.flcore.trainmodel.transformer_layer import ViTBackbone
from system.models.transformer_layer import ViTBackbone

def as_tuple(x):
    return x if isinstance(x, tuple) else (x, x)

class FeatureEmbedding(nn.Module):
    def __init__(self, in_channels, out_channels):

        super(FeatureEmbedding, self).__init__()
        # Conv + DW-PW + DW-PW
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels//4, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(out_channels//4),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
            
            nn.Conv3d(out_channels//4, out_channels//2, [3, 3, 3], stride=1, padding=1),
            nn.Conv3d(out_channels//2, out_channels//2, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(out_channels//2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(out_channels//2, out_channels, [3, 3, 3], stride=1, padding=1),
            nn.Conv3d(out_channels, out_channels, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
        )
        
        self.apply(self.init_weights)
        
    @torch.no_grad()
    def init_weights(self, m):
        if isinstance(m, nn.Conv3d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            # nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm3d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        '''
        x : [B, C, T, H, W] = [B, 3, 160, 128, 128]
        stem_feat : [B, dim, 160, 32, 32]
        '''
        #print(f'x_before_stem: {x.shape}')
        stem_feat = self.conv(x)
        #print(f'stem_feat: {stem_feat.shape}')
        return stem_feat
    
class Predictor(nn.Module):
    '''
        从特征图中提取信号,特征图 [B, C, T, H, W] = [B, 64, 40, 4, 4]
        1. 3D Upsample -> [B, 64, 160, 4, 4]
        2. frame squeeze * 2 -> [B, 64, 160]
        3. channel squeeze -> [B, 1, 160] -> [B, 160]
    '''
    def __init__(self, out_channels):
        super(Predictor, self).__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=(2,1,1)),
            nn.Conv3d(out_channels, out_channels, [3, 1, 1], stride=1, padding=(1,0,0)),   
            nn.BatchNorm3d(out_channels),
            nn.ELU(),
            
            nn.Upsample(scale_factor=(2,1,1)),
            nn.Conv3d(out_channels, out_channels//2, [3, 1, 1], stride=1, padding=(1,0,0)),   
            nn.BatchNorm3d(out_channels//2),
            nn.ELU(),
        )
        
        self.channel_squeeze = nn.Conv1d(out_channels//2, 1, 1,stride=1, padding=0)
        
    def forward(self, x):
        x_upsample = self.upsample(x)
        x_frame_squeeze = torch.mean(x_upsample, 4)
        x_frame_squeeze = torch.mean(x_frame_squeeze, 3)    # [B, 64, 160]
        x_channel_squeeze = self.channel_squeeze(x_frame_squeeze)  # [B, 1, 160]
        rPPG = x_channel_squeeze.squeeze(1)  # [B, 160]
        return rPPG, x_frame_squeeze

class ViT(nn.Module):

    def __init__(
        self, 
        patches: int = 16,
        dim: int = 768,
        ff_dim: int = 3072,
        num_heads: int = 12,
        num_layers: int = 12,
        dropout_rate: float = 0.2,
        in_channels: int = 3, 
        num_frames: int = 160,
        theta: float = 0.2,
        image_size: Optional[int] = None,
    ):
        super().__init__()

        
        self.frame = num_frames
        self.dim = dim
        
        # Image and patch sizes
        ft, fh, fw = as_tuple(patches)  # patch sizes, ft = 4 ==> 160/4=40
        
        # feature_embedding Block
        self.feature_embedding = FeatureEmbedding(in_channels, dim)

        # Patch embedding    [4x16x16]conv
        self.patch_embedding = nn.Conv3d(dim, dim, kernel_size=(ft, fh, fw), stride=(ft, fh, fw))
        
        # Transformer
        self.vit_block = ViTBackbone(num_layers=num_layers, dim=dim, num_heads=num_heads, 
                                       ff_dim=ff_dim, dropout=dropout_rate)
                
        
        self.predictor = Predictor(dim)    


    def forward(self, inputs):
        x = inputs['input_clip']
        
        # x = torch.diff(x, n=1, dim=2, prepend=x[:, :, 0:1, :, :])  # [B, C, T, H, W]

        b, c, t, fh, fw = x.shape
        
        stem_feat = self.feature_embedding(x)  # [B, dim, 160, 32, 32]
        
        #print(f'x_after_stem: {stem_feat.shape}')
        
        x = self.patch_embedding(stem_feat)  # [B, dim, 40, 4, 4]
        #print(f"x_after_patch_embedding1: {x.shape}")
        x = x.flatten(2).transpose(1, 2)  # [B, 40*4*4, dim]
        
        
        #print(f"x_after_patch_embedding: {x.shape}")
        
        trans_features = self.vit_block(x)   # [B, 40*4*4, dim]
        
        #print(f'trans_features.shape : {trans_features.shape}')
        
        # upsampling heads
        features_last = trans_features.transpose(1, 2).view(b, self.dim, t//4, 4, 4) # [B, 64, 40, 4, 4]
        
        rPPG, final_feature = self.predictor(features_last)  # [B, 160]
        
        #print(f'rPPG.shape : {rPPG.shape}')
        
        outputs = {
            'rPPG': rPPG,
            'features_last' : features_last,
        }
        
        return outputs
