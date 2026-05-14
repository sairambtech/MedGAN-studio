import torch
import pandas as pd
from pathlib import Path
from torchvision.utils import save_image

from .config import DEVICE


# ─── Class-balanced allocation ────────────────────────────────────────────────

def allocate_synth_per_class(class_counts: dict, synthetic_total: int):
    classes = list(class_counts.keys())
    if not classes or synthetic_total <= 0:
        return {c: 0 for c in classes}

    max_real = max(class_counts.values())
    deficit  = {c: max(0, max_real - class_counts[c]) for c in classes}
    total_def = sum(deficit.values())

    if total_def >= synthetic_total:
        alloc = {
            c: int(round(synthetic_total * (deficit[c] / max(total_def, 1))))
            for c in classes
        }
    else:
        alloc    = dict(deficit)
        leftover = synthetic_total - total_def
        for i, c in enumerate(classes):
            alloc[c] += leftover // len(classes) + (1 if i < leftover % len(classes) else 0)

    # Fix rounding drift
    diff = synthetic_total - sum(alloc.values())
    if diff != 0 and classes:
        alloc[classes[0]] += diff

    return alloc


# ─── Synthetic image generation ───────────────────────────────────────────────

@torch.no_grad()
def generate_synthetic(
    G, class_to_idx, n_per_class, latent_dim,
    out_dir, batch=32, log_callback=None
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    G.eval()
    rows = []

    for cls, n in n_per_class.items():
        if n <= 0:
            continue

        cls_dir = out_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        idx      = class_to_idx[cls]
        produced = 0

        while produced < n:
            b    = min(batch, n - produced)
            z    = torch.randn(b, latent_dim, device=DEVICE)
            y    = torch.full((b,), idx, dtype=torch.long, device=DEVICE)
            imgs = (G(z, y).clamp(-1, 1) + 1) / 2   # → [0, 1]

            for i in range(b):
                fn = f"synth_{cls}_{produced + i:05d}.png"
                save_image(imgs[i], cls_dir / fn)
                rows.append({
                    "image_name":  fn,
                    "class_label": cls,
                    "path":        str(cls_dir / fn),
                    "synthetic":   1,
                })
            produced += b

        if log_callback:
            log_callback(f"  Generated {produced} images for class '{cls}'")

    return pd.DataFrame(rows)