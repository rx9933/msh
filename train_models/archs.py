"""All network architectures + a name -> builder registry.

Every builder has the signature  build(d_in, d_out, **kw) -> nn.Module.
Layer names match the old dinotorch_lite classes, so old checkpoints still load.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from paths import GRID


def _mlp(dims, act):
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers += [nn.Linear(a, b)] + ([act()] if i < len(dims) - 2 else [])
    return nn.Sequential(*layers)


class GenericDense(nn.Module):
    """RBNO core: 4 hidden GELU layers (reduced basis -> reduced basis)."""
    def __init__(self, d_in, d_out, width=200):
        super().__init__()
        self.hidden1, self.hidden2 = nn.Linear(d_in, width), nn.Linear(width, width)
        self.hidden3, self.hidden4 = nn.Linear(width, width), nn.Linear(width, width)
        self.output, self.act = nn.Linear(width, d_out), nn.GELU()

    def forward(self, x):
        for h in (self.hidden1, self.hidden2, self.hidden3, self.hidden4):
            x = self.act(h(x))
        return self.output(x)


class GenericDenseSkip(nn.Module):
    """POSA core: GELU dense network with residual (skip) hidden layers.
    NOTE: the original GenericDenseSkipGeneral is not in the repo; this is a reconstruction."""
    def __init__(self, d_in, d_out, width=256, n_hidden=4):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(n_hidden))
        self.out, self.act = nn.Linear(width, d_out), nn.GELU()

    def forward(self, x):
        x = self.act(self.inp(x))
        for h in self.hidden:
            x = x + self.act(h(x))
        return self.out(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm, self.fc1, self.fc2, self.act = nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.GELU()

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class _ProjBlocksProj(nn.Module):
    """input_proj -> residual blocks -> output_proj."""
    def forward(self, x):
        x = self.input_proj(x)
        for b in self.blocks:
            x = b(x)
        return self.output_proj(x)


class EncoderLarger(_ProjBlocksProj):
    """ED / DIED: full-space residual encoder (dM=8321 -> dQ=1024 for Helmholtz)."""
    def __init__(self, d_in, d_out, n_blocks=6):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(d_in, 2048), nn.GELU(), nn.Linear(2048, 1024), nn.GELU(), nn.Linear(1024, 512))
        self.blocks = nn.ModuleList(ResidualBlock(512) for _ in range(n_blocks))
        self.output_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 384), nn.GELU(), nn.Linear(384, d_out))


class EncoderLargerFlip(_ProjBlocksProj):
    """Mirror image of EncoderLarger (data 1024 -> parameter 8321): its layers in reverse order. Initialise with flip_init."""
    def __init__(self, d_in, d_out, n_blocks=6):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(d_in, 384), nn.GELU(), nn.Linear(384, 512), nn.LayerNorm(512))
        self.blocks = nn.ModuleList(ResidualBlock(512) for _ in range(n_blocks))
        self.output_proj = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, d_out))


class MLP(nn.Module):
    """Plain 3-layer ReLU MLP (data -> map baseline)."""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = _mlp([d_in, 512, 256, d_out], nn.ReLU)

    def forward(self, x):
        return self.net(x)


class MtoQTranslator(nn.Module):
    """POSIED / POED: small encoder -> GELU core -> decoder."""
    def __init__(self, d_in, d_out, width=200):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.neural_network = nn.Sequential(nn.Linear(128, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 128))
        self.decoder = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, d_out))

    def forward(self, x):
        return self.decoder(self.neural_network(self.encoder(x)))


class QtoMTranslator(nn.Module):
    """EDINV: encoder -> latent -> decoder."""
    def __init__(self, d_in, d_out, latent=256):
        super().__init__()
        self.encoder = _mlp([d_in, 512, 256, latent], nn.ReLU)
        self.decoder = _mlp([latent, 256, 512, 512, d_out], nn.ReLU)

    def forward(self, x):
        return self.decoder(self.encoder(x))


# ---- convolutional networks: the parameter is an image, so edges stay sharp ---------------------------------------------------

H = 65    # image side: 64x64 mesh squares -> 65x65 vertices (+ the square centres as a 2nd channel), see grid.py


class Grid(nn.Module):
    """parameter dof vector (8321) <-> image (2, H, H); the index map is computed once by grid.py."""
    def __init__(self):
        super().__init__()
        assert Path(GRID).exists(), f"{GRID} missing: run `python grid.py` (dolfin env) first"
        self.register_buffer("idx", torch.from_numpy(np.load(GRID)).long())

    def to_image(self, x):                  # (B, 8321) -> (B, 2, H, H)
        return x.new_zeros(len(x), 2 * H * H).index_copy(1, self.idx, x).view(-1, 2, H, H)

    def to_dofs(self, img):                 # (B, 2, H, H) -> (B, 8321)
        return img.flatten(1)[:, self.idx]


class _Flat(nn.Module):
    """(..., d) tensors in and out, also a single unbatched sample (as torch.func.vmap passes it). Subclasses implement core((B, d))."""
    def forward(self, x):
        return self.core(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], -1)


class ConvBlock(nn.Module):
    """Pre-activation residual block: x + conv(act(norm(conv(act(norm(x)))))), resolution and width unchanged."""
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1),
                                  nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class ConvForward(_Flat):
    """parameter -> data. Full-resolution residual stage first (keeps edges), then stride-2 stages, then a dense head."""
    def __init__(self, d_in, d_out, ch=(16, 32, 64, 64)):
        super().__init__()
        self.grid, self.stem = Grid(), nn.Conv2d(2, ch[0], 3, padding=1)
        stages, res = [], H
        for i, c in enumerate(ch):
            if i:
                stages.append(nn.Conv2d(ch[i - 1], c, 3, stride=2, padding=1)); res = (res - 1) // 2 + 1
            stages.append(ConvBlock(c))
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(nn.GroupNorm(8, ch[-1]), nn.GELU(), nn.Flatten(), nn.Linear(ch[-1] * res * res, 512), nn.GELU(),
                                  nn.Linear(512, d_out))

    def core(self, x):
        return self.head(self.stages(self.stem(self.grid.to_image(x))))


class ConvInverse(_Flat):
    """data -> parameter. Dense layer to a coarse feature map, then nearest-upsample + conv + residual blocks up to the full
    65x65 image, with two residual blocks at full resolution to sharpen the edges; no pooling bottleneck, linear output."""
    def __init__(self, d_in, d_out, ch=(64, 64, 32, 16), start=9, hidden=512):
        super().__init__()
        self.grid, self.ch, self.start = Grid(), ch[0], start
        self.fc = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, ch[0] * start * start))
        stages, res = [ConvBlock(ch[0])], start
        for i, c in enumerate(ch[1:], 1):
            res = 2 * res - 1                                           # 9 -> 17 -> 33 -> 65
            stages += [nn.Upsample(size=res, mode="nearest"), nn.Conv2d(ch[i - 1], c, 3, padding=1), ConvBlock(c)]
        assert res == H, f"start={start} and {len(ch)} stages end at {res}, not {H}"
        self.stages = nn.Sequential(*stages, ConvBlock(ch[-1]), nn.GroupNorm(8, ch[-1]), nn.GELU(), nn.Conv2d(ch[-1], 2, 3, padding=1))

    def core(self, x):
        return self.grid.to_dofs(self.stages(self.fc(x).view(-1, self.ch, self.start, self.start)))


# ---- reversible networks: a trained forward net run / initialised backwards -------------------------------------------------

def gelu_inverse(y):
    """Inverse of GELU on its monotone branch x >= -0.7518 (by bisection); y below GELU's minimum (-0.17) is clipped to it."""
    y = y.clamp(min=-0.16997)
    lo, hi = torch.full_like(y, -0.7518), y.clamp(min=0) + 0.2
    for _ in range(30):
        mid = (lo + hi) / 2
        up = F.gelu(mid) < y
        lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
    return (lo + hi) / 2


class ReverseDense(nn.Module):
    """GenericDense (RBNO) run backwards: its linear layers replaced by pseudo-inverses (flip_init) and GELU by its inverse.
    d_in = the forward net's d_out, d_out = its d_in."""
    def __init__(self, d_in, d_out, width=200, n_hidden=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(n_hidden))
        self.out = nn.Linear(width, d_out)

    def forward(self, x):
        x = self.inp(x)
        for h in self.hidden:
            x = h(gelu_inverse(x))
        return self.out(gelu_inverse(x))


def units(model):
    """Weight-carrying layers in forward order: Linear / LayerNorm / ResidualBlock (blocks are not entered)."""
    out = []
    for c in model.children():
        out += [c] if isinstance(c, (nn.Linear, nn.LayerNorm, ResidualBlock)) else units(c)
    return out


@torch.no_grad()
def flip_init(src, dst):
    """Initialise `dst` (a mirror-image architecture) from a trained `src`: src's layers in reverse order, each replaced by
    its approximate inverse. Linear y = Wx + b -> W^+ (y - b) (truncated pseudo-inverse); residual block x + g(x) -> x - g(x)
    (first-order inverse); LayerNorm copied."""
    S, D = units(src)[::-1], units(dst)
    assert len(S) == len(D), f"{type(src).__name__} / {type(dst).__name__} are not mirror images ({len(S)} vs {len(D)} layers)"
    for s, d in zip(S, D):
        if isinstance(s, nn.Linear):
            W = torch.linalg.pinv(s.weight.to(d.weight.device), rtol=1e-2)   # truncated: ill-conditioned directions are not inverted
            assert d.weight.shape == W.shape, f"layer shapes do not mirror: {tuple(s.weight.shape)} vs {tuple(d.weight.shape)}"
            d.weight.copy_(W); d.bias.copy_(-W @ s.bias.to(W.device))
        else:
            d.load_state_dict(s.state_dict())
            if isinstance(s, ResidualBlock):
                d.fc2.weight.neg_(); d.fc2.bias.neg_()


ARCHS = {
    "dense": GenericDense,
    "dense_skip": GenericDenseSkip,
    "encoder_larger": EncoderLarger,
    "encoder_larger_flip": EncoderLargerFlip,
    "mlp": MLP,
    "m2q": MtoQTranslator,
    "q2m": QtoMTranslator,
    "conv_fwd": ConvForward,
    "conv_inv": ConvInverse,
    "reverse_dense": ReverseDense,
}


def build(arch, d_in, d_out, **kw):
    return ARCHS[arch](d_in, d_out, **kw)


def load_net(run, device="cpu"):
    """The trained network saved in results/.../<run>/model.pth (eval mode)."""
    ckpt = torch.load(Path(run) / "model.pth", map_location=device)
    net = build(ckpt["arch"], ckpt["d_in"], ckpt["d_out"], **ckpt["arch_kw"]).to(device)
    net.load_state_dict(ckpt["state_dict"])
    return net.eval()
