"""Networks. All output raw logits over K classes."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Raw-row control. 3 x 64 hidden like Wang et al. 2026's MLP baseline."""
    def __init__(self, in_dim, K, hidden=64, depth=3, dropout=0.1):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, K))

    def forward(self, x):
        return self.net(x.flatten(1))


class SmallCNN(nn.Module):
    """Main CNN for 5x5..7x7 grids: 2 x [3x3 conv, BN, ReLU], no pooling, dropout, linear head (~20k params)."""
    def __init__(self, H, W, K, c1=32, c2=64, dropout=0.3):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
                               nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c2 * H * W, K))

    def forward(self, x):
        return self.head(self.f(x))


class MedeirosCNN(nn.Module):
    """Medeiros et al. 2023 'Basic CNN': Conv(32, 3x3, same) -> MaxPool(2x2, stride 1, same) -> Flatten -> Dense(K)."""
    def __init__(self, H, W, K):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
                               nn.ZeroPad2d((0, 1, 0, 1)), nn.MaxPool2d(2, stride=1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * H * W, K))

    def forward(self, x):
        return self.head(self.f(x))


class WangCNN(nn.Module):
    """Wang et al. 2026 (from the NCTD paper): 4 x [Conv 64 3x3, BN, ReLU] -> global avg pool -> dropout 0.5 -> FC."""
    def __init__(self, H, W, K, ch=64):
        super().__init__()
        blocks, c = [], 1
        for _ in range(4):
            blocks += [nn.Conv2d(c, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU()]
            c = ch
        self.f = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(ch, K))

    def forward(self, x):
        return self.head(self.f(x))


def build(name, input_shape, K):
    if name == "mlp":
        import numpy as np
        return MLP(int(np.prod(input_shape)), K)
    _, H, W = input_shape
    return {"cnn_small": SmallCNN, "cnn_medeiros": MedeirosCNN, "cnn_wang": WangCNN}[name](H, W, K)
