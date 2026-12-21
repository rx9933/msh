"""All network architectures + a name -> builder registry.

Every builder has the signature  build(d_in, d_out, **kw) -> nn.Module.
Layer names match the old dinotorch_lite classes, so old checkpoints still load.
"""
import torch
from torch import nn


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
        self.inp, self.out = nn.Linear(d_in, width), nn.Linear(width, d_out)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(n_hidden))
        self.act = nn.GELU()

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


class EncoderLarger(nn.Module):
    """ED / DIED: full-space residual encoder (dM=8321 -> dQ=1024 for Helmholtz)."""
    def __init__(self, d_in, d_out, n_blocks=6):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(d_in, 2048), nn.GELU(), nn.Linear(2048, 1024), nn.GELU(), nn.Linear(1024, 512))
        self.blocks = nn.ModuleList(ResidualBlock(512) for _ in range(n_blocks))
        self.output_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 384), nn.GELU(), nn.Linear(384, d_out))

    def forward(self, x):
        x = self.input_proj(x)
        for b in self.blocks:
            x = b(x)
        return self.output_proj(x)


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
    """EDINV (L2): encoder -> latent -> decoder. With width set, a GELU core sits in the latent space (EDINV H1)."""
    def __init__(self, d_in, d_out, latent=256, width=None):
        super().__init__()
        self.encoder = _mlp([d_in, 512, 256, latent], nn.ReLU)
        self.decoder = _mlp([latent, 256, 512, 512, d_out], nn.ReLU)
        self.neural_network = None if width is None else nn.Sequential(
            nn.Linear(latent, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, latent))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z if self.neural_network is None else self.neural_network(z))


ARCHS = {
    "dense": GenericDense,
    "dense_skip": GenericDenseSkip,
    "encoder_larger": EncoderLarger,
    "mlp": MLP,
    "m2q": MtoQTranslator,
    "q2m": QtoMTranslator,
}


def build(arch, d_in, d_out, **kw):
    return ARCHS[arch](d_in, d_out, **kw)
