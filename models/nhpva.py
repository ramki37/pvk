# models/nhpva.py
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import spconv.pytorch as spconv  # optional; falls back if missing
    SPConvAvailable = True
except Exception:
    SPConvAvailable = False

class SparseConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, use_sparse=True):
        super().__init__()
        self.use_sparse = use_sparse and SPConvAvailable
        # NOTE: Placeholder; even if sparse requested, we use dense Conv3d for simplicity
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class PointNetLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim//2),
            nn.ReLU(),
            nn.Linear(out_dim//2, out_dim),
            nn.ReLU(),
        )

    def forward(self, points):
        # points: [..., C]
        return self.mlp(points)

class RegionalAttention(nn.Module):
    def __init__(self, in_channels, reduced_dim=64):
        super().__init__()
        self.q = nn.Linear(in_channels, reduced_dim)
        self.k = nn.Linear(in_channels, reduced_dim)
        self.v = nn.Linear(in_channels, reduced_dim)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.out = nn.Linear(reduced_dim, in_channels)

    def forward(self, voxel_f, point_f):
        # voxel_f: [B, R, C], point_f: [B, R, C]
        q = self.q(voxel_f)
        k = self.k(point_f)
        v = self.v(point_f)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1) ** 0.5), dim=-1)
        out = torch.matmul(attn, v)
        out = self.out(out)
        fused = self.gamma * out + voxel_f
        return fused

class DetectionHead(nn.Module):
    def __init__(self, in_ch, num_classes=3):
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Linear(in_ch, in_ch//2),
            nn.ReLU(),
            nn.Linear(in_ch//2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(in_ch, in_ch//2),
            nn.ReLU(),
            nn.Linear(in_ch//2, 7),  # x,y,z,l,w,h,yaw
        )

    def forward(self, x):
        cls = self.cls_head(x)
        reg = self.reg_head(x)
        return cls, reg

class BaseNHPVA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels = cfg.get('voxel_feature_channels', [4, 32, 64, 128, 256])
        self.voxel_blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.voxel_blocks.append(SparseConvBlock(channels[i], channels[i+1]))

        self.point_mlp = PointNetLayer(4, cfg.get('point_feature_dim', 256))
        self.fusion = RegionalAttention(cfg.get('point_feature_dim', 256))
        self.head = DetectionHead(cfg.get('point_feature_dim', 256), num_classes=3)

    def forward(self, voxel_input, point_input):
        # voxel_input: [B, C, D, H, W] (dense placeholder)
        x = voxel_input
        for blk in self.voxel_blocks:
            x = blk(x)

        B = x.shape[0]
        # simple global average pool over spatial dims -> [B, C]
        region_feat = x.view(B, x.shape[1], -1).mean(-1).unsqueeze(1)  # [B, 1, C]

        # point_input expected as [B, R, 4]; map via MLP to [B, R, C]
        pfeat = self.point_mlp(point_input)

        # If region_feat has R=1 but pfeat has R>1, tile region_feat to match R
        if region_feat.shape[1] != pfeat.shape[1]:
            region_feat = region_feat.expand(B, pfeat.shape[1], x.shape[1])  # [B, R, C]


        fused = self.fusion(region_feat, pfeat)
        fused_flat = fused.reshape(-1, fused.shape[-1])
        cls, reg = self.head(fused_flat)
        return cls, reg

class NHPVA(BaseNHPVA):
    def __init__(self, cfg):
        super().__init__(cfg)

class R_NHPVA(BaseNHPVA):
    def __init__(self, cfg):
        super().__init__(cfg)
        # Potential robustness-specific layers could be added here.
