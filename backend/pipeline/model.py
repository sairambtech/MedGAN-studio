import torch
import torch.nn as nn
from .config import DEVICE


# ─── Generator ────────────────────────────────────────────────────────────────

class Generator(nn.Module):
    def __init__(self, latent_dim=128, n_classes=2, img_channels=1, base=64, embed_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.embed      = nn.Embedding(n_classes, embed_dim)
        in_ch           = latent_dim + embed_dim

        def block(ic, oc, k=4, s=2, p=1, bn=True):
            layers: list[nn.Module] = [nn.ConvTranspose2d(ic, oc, k, s, p, bias=False)]
            if bn: layers.append(nn.BatchNorm2d(oc))
            layers.append(nn.ReLU(True))
            return nn.Sequential(*layers)

        self.net = nn.Sequential(
            block(in_ch,   base * 8, k=4, s=1, p=0),  # 1   → 4
            block(base*8,  base * 8),                   # 4   → 8
            block(base*8,  base * 4),                   # 8   → 16
            block(base*4,  base * 2),                   # 16  → 32
            block(base*2,  base),                        # 32  → 64
            block(base,    base // 2),                   # 64  → 128
            nn.ConvTranspose2d(base // 2, img_channels, 4, 2, 1),  # 128 → 256
            nn.Tanh(),
        )

    def forward(self, z, y):
        e = self.embed(y).unsqueeze(-1).unsqueeze(-1)
        z = z.view(z.size(0), z.size(1), 1, 1)
        return self.net(torch.cat([z, e], dim=1))


# ─── Discriminator ────────────────────────────────────────────────────────────

class Discriminator(nn.Module):
    def __init__(self, n_classes=2, img_channels=1, base=64, embed_dim=64, img_size=256):
        super().__init__()
        self.img_size  = img_size
        self.embed_dim = embed_dim
        self.embed     = nn.Embedding(n_classes, embed_dim * img_size * img_size)
        in_ch          = img_channels + embed_dim

        def sn(m): return nn.utils.spectral_norm(m)

        def block(ic, oc, bn=True):
            layers: list[nn.Module] = [sn(nn.Conv2d(ic, oc, 4, 2, 1))]
            if bn: layers.append(nn.BatchNorm2d(oc))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.net = nn.Sequential(
            block(in_ch,   base,    bn=False),  # 256 → 128
            block(base,    base*2),              # 128 → 64
            block(base*2,  base*4),              # 64  → 32
            block(base*4,  base*8),              # 32  → 16
            block(base*8,  base*8),              # 16  → 8
            block(base*8,  base*8),              # 8   → 4
            sn(nn.Conv2d(base*8, 1, 4, 1, 0)),  # 4   → 1
        )

    def forward(self, x, y):
        B = x.size(0)
        e = self.embed(y).view(B, self.embed_dim, self.img_size, self.img_size)
        return self.net(torch.cat([x, e], dim=1)).view(B)


# ─── Weight Initialization ────────────────────────────────────────────────────

def weights_init(m):
    cn = m.__class__.__name__
    if "Conv" in cn:
        try: nn.init.normal_(m.weight.data, 0.0, 0.02)
        except: pass
    elif "BatchNorm" in cn:
        try:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
        except: pass