"""Networks that see pixels only, and the frame stack on the GPU."""
import torch
import torch.nn as nn

STACK = 4


class Student(nn.Module):
    """Imitation network: 4 gray images -> steering and pedal in [0, 1]. The auxiliary head predicts the teacher's inputs and is used in training only."""

    def __init__(self, n_aux: int = 0, width: int = 1):
        super().__init__()
        w = width
        self.conv = nn.Sequential(nn.Conv2d(STACK, 32 * w, 8, 4), nn.ReLU(), nn.Conv2d(32 * w, 64 * w, 4, 2), nn.ReLU(), nn.Conv2d(64 * w, 64 * w, 3, 1),
                                  nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64 * w * 64, 512), nn.ReLU())
        self.head = nn.Linear(512, 2)
        self.aux = nn.Linear(512, n_aux) if n_aux else None

    def forward(self, img: torch.Tensor):
        z = self.fc(self.conv(img.float() / 255.0))
        return torch.sigmoid(self.head(z)), (self.aux(z) if self.aux is not None else None)


class Frames:
    """Keeps the last 4 images of every environment; a new episode starts with 4 copies of its first image."""

    def __init__(self, img, device):
        self.dev = device
        self.s = torch.from_numpy(img.copy()).to(device)[:, None].repeat(1, STACK, 1, 1)

    def push(self, img, first) -> torch.Tensor:
        x = torch.from_numpy(img.copy()).to(self.dev)
        s = torch.cat([self.s[:, 1:], x[:, None]], 1)
        f = torch.from_numpy(first.astype(bool)).to(self.dev)
        if f.any():
            s[f] = x[f][:, None].repeat(1, STACK, 1, 1)
        self.s = s
        return s


class Ema:
    def __init__(self, net: nn.Module, decay: float):
        self.d, self.w = decay, {k: v.detach().clone() for k, v in net.state_dict().items()}

    def update(self, net: nn.Module) -> None:
        with torch.no_grad():
            for k, v in net.state_dict().items():
                self.w[k].lerp_(v, 1 - self.d)
