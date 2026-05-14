import torch
import torch.nn as nn
from pathlib import Path
from torchvision.utils import make_grid, save_image

from .model import Generator, Discriminator, weights_init
from .dataset import make_loader
from .config import DEVICE


def train_cgan(
    df, images_dir, class_to_idx,
    epochs=20, batch_size=16, latent_dim=128,
    lr_g=2e-4, lr_d=2e-4, beta1=0.5,
    log_every=50, ckpt_dir=None, sample_dir=None,
    log_callback=None, cancel_flag=None,
):
    n_classes = len(class_to_idx)
    loader    = make_loader(df, images_dir, class_to_idx, batch_size=batch_size)

    G = Generator(latent_dim=latent_dim, n_classes=n_classes).to(DEVICE)
    D = Discriminator(n_classes=n_classes).to(DEVICE)
    G.apply(weights_init)
    D.apply(weights_init)

    optG = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(beta1, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(beta1, 0.999))
    bce  = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(min(8 * n_classes, 32), latent_dim, device=DEVICE)
    fixed_y = torch.tensor(
        [i % n_classes for i in range(fixed_z.size(0))], device=DEVICE
    )

    history = []
    step    = 0

    for epoch in range(1, epochs + 1):

        for real, y in loader:
            if cancel_flag and cancel_flag.get("stop"):
                break

            real  = real.to(DEVICE)
            y     = y.to(DEVICE)
            B     = real.size(0)
            ones  = torch.ones(B,  device=DEVICE)
            zeros = torch.zeros(B, device=DEVICE)

            # ── Train Discriminator ──────────────────────────────────────────
            optD.zero_grad(set_to_none=True)
            z    = torch.randn(B, latent_dim, device=DEVICE)
            fake = G(z, y).detach()
            d_loss = bce(D(real, y), ones) + bce(D(fake, y), zeros)
            d_loss.backward()
            optD.step()

            # ── Train Generator ──────────────────────────────────────────────
            optG.zero_grad(set_to_none=True)
            z    = torch.randn(B, latent_dim, device=DEVICE)
            fake = G(z, y)
            g_loss = bce(D(fake, y), ones)
            g_loss.backward()
            optG.step()

            step += 1
            if step % log_every == 0:
                msg = (f"epoch {epoch}/{epochs}  step {step}  "
                       f"D={d_loss.item():.4f}  G={g_loss.item():.4f}")
                if log_callback: log_callback(msg)
                history.append({
                    "epoch": epoch, "step": step,
                    "d_loss": float(d_loss.item()),
                    "g_loss": float(g_loss.item()),
                })

        # ── End of epoch ────────────────────────────────────────────────────
        if cancel_flag and cancel_flag.get("stop"):
            if log_callback: log_callback("Training cancelled.")
            break

        # Save checkpoint
        if ckpt_dir:
            ckpt_dir = Path(ckpt_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "G":            G.state_dict(),
                "D":            D.state_dict(),
                "class_to_idx": class_to_idx,
                "latent_dim":   latent_dim,
                "epoch":        epoch,
            }, ckpt_dir / "latest.pt")

        # Save sample preview grid
        if sample_dir:
            sample_dir = Path(sample_dir)
            sample_dir.mkdir(parents=True, exist_ok=True)
            G.eval()
            with torch.no_grad():
                preview = G(fixed_z, fixed_y).clamp(-1, 1)
            G.train()
            grid = make_grid((preview + 1) / 2, nrow=min(8, preview.size(0)))
            save_image(grid, sample_dir / f"epoch_{epoch:03d}.png")
            save_image(grid, sample_dir / "latest_preview.png")

        if log_callback:
            log_callback(f"✅ Epoch {epoch}/{epochs} complete.")

    return G, D, history