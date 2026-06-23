"""
PointNet-based bone reconstruction model.

Architecture (matches the paper):
  Encoder : PointNet shared-MLP + max-pooling → global descriptor (1024-d)
  Decoder : point-wise regression MLP
            [global_1024 || local_64] → 512 → 256 → 128 → 3
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNetEncoder(nn.Module):
    """
    PointNet encoder.
    Processes (B, N, 3) → global_feat (B, 1024) + local_feat (B, 64, N).
    local_feat is passed to the decoder for per-point regression.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3,    64,   1)
        self.conv2 = nn.Conv1d(64,   64,   1)
        self.conv3 = nn.Conv1d(64,   128,  1)
        self.conv4 = nn.Conv1d(128,  1024, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(128)
        self.bn4 = nn.BatchNorm1d(1024)

    def forward(self, x):
        # x: (B, N, 3)
        x = x.transpose(1, 2)                          # (B, 3, N)
        x1 = F.relu(self.bn1(self.conv1(x)))           # (B, 64, N)
        x2 = F.relu(self.bn2(self.conv2(x1)))          # (B, 64, N)  ← local features
        x3 = F.relu(self.bn3(self.conv3(x2)))          # (B, 128, N)
        x4 = F.relu(self.bn4(self.conv4(x3)))          # (B, 1024, N)

        global_feat = x4.max(dim=2)[0]                 # (B, 1024)
        return global_feat, x2                         # x2 = local per-point feats


class RegressionDecoder(nn.Module):
    """
    Point-wise regression decoder.
    For every input point: concatenates the global descriptor with its
    local features and regresses the corrected 3-D position.
    """

    def __init__(self, dropout=0.3):
        super().__init__()
        # 1024 (global) + 64 (local) = 1088
        self.conv1 = nn.Conv1d(1088, 512, 1)
        self.conv2 = nn.Conv1d(512,  256, 1)
        self.conv3 = nn.Conv1d(256,  128, 1)
        self.conv4 = nn.Conv1d(128,    3, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

        self.drop = nn.Dropout(dropout)

    def forward(self, global_feat, local_feat):
        # global_feat : (B, 1024)
        # local_feat  : (B, 64, N)
        N = local_feat.shape[2]
        g = global_feat.unsqueeze(2).expand(-1, -1, N)  # (B, 1024, N)
        x = torch.cat([g, local_feat], dim=1)            # (B, 1088, N)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)                                # (B, 3, N)
        return x.transpose(1, 2)                         # (B, N, 3)


class BoneReconstructionNet(nn.Module):
    """
    Full model: fragmented bone point cloud → reconstructed healthy bone.

    Input  : (B, N, 3)  — fragmented bone (normalized)
    Output : (B, N, 3)  — predicted healthy bone positions
    """

    def __init__(self, dropout=0.3):
        super().__init__()
        self.encoder = PointNetEncoder()
        self.decoder = RegressionDecoder(dropout=dropout)

    def forward(self, x):
        global_feat, local_feat = self.encoder(x)
        delta = self.decoder(global_feat, local_feat)  # (B, N, 3) correction
        return x + delta  # residual: learn offset from input, not absolute position

    def count_parameters(self):
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return n

    def model_size_mb(self):
        return self.count_parameters() * 4 / 1e6  # float32
