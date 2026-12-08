"""
Network architecture.

    input [B,1,4096] raw vibration segment (64 ms at 64 kHz)
      |  FeatureExtractor  (1-D CNN, "wide first kernel" WDCNN-style)
      v  f  [B,128]  (global avg+max pooling)
      |  Bottleneck = ADAPTATION LAYER (DDC): FC 128->128 + BN + ReLU
      v  z  [B,128]   <- MMD loss is computed here between source and target
      |  Classifier: FC 128 -> 3
      v  logits

DANN adds a DomainDiscriminator on z behind a Gradient Reversal Layer.
"""
import torch
import torch.nn as nn
from torch.autograd import Function


def conv_block(cin, cout, k, s=1, p=None):
    p = k // 2 if p is None else p
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, p), nn.BatchNorm1d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool1d(2))


class FeatureExtractor(nn.Module):
    """Wide first kernel (64 taps, stride 16) acts as a learnable band-pass
    filter bank + downsampler and suppresses high-frequency noise; the following
    small kernels build a hierarchy of impulse / periodicity detectors."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(1, 16, 64, s=16, p=24),   # 4096 -> 256 -> 128
            conv_block(16, 32, 3),               # 128 -> 64
            conv_block(32, 64, 3),               # 64 -> 32
            conv_block(64, 64, 3),               # 32 -> 16
            conv_block(64, 64, 3),               # 16 -> 8
        )
        # global average + max pooling over time: the position of an impact in
        # the window is random, so the descriptor must be shift-invariant
        self.out_dim = 64 * 2

    def forward(self, x):
        h = self.net(x)
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)


class Net(nn.Module):
    def __init__(self, n_classes=3, bottleneck=128):
        super().__init__()
        self.features = FeatureExtractor()
        self.bottleneck = nn.Sequential(nn.Linear(self.features.out_dim, bottleneck),
                                        nn.BatchNorm1d(bottleneck), nn.ReLU(inplace=True),
                                        nn.Dropout(0.3))
        self.classifier = nn.Linear(bottleneck, n_classes)

    def forward(self, x, return_feat=False):
        z = self.bottleneck(self.features(x))
        logits = self.classifier(z)
        return (logits, z) if return_feat else logits


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def grad_reverse(x, alpha=1.0):
    """Identity in the forward pass, multiplies gradient by -alpha in backward."""
    return _GradReverse.apply(x, alpha)


class DomainDiscriminator(nn.Module):
    def __init__(self, in_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(inplace=True),
                                 nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, z, alpha=1.0):
        return self.net(grad_reverse(z, alpha)).squeeze(1)
