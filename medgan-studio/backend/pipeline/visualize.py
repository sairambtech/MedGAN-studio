import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image


# ─── Sample Grid ──────────────────────────────────────────────────────────────

def save_sample_grid(image_paths, out_path, n=16, title="Samples"):
    paths = list(image_paths)[:n]
    if not paths:
        return None

    cols = min(4, len(paths))
    rows = math.ceil(len(paths) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")
    for ax, p in zip(axes, paths):
        try:
            ax.imshow(Image.open(p).convert("L"), cmap="gray")
        except Exception:
            pass

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return str(out_path)


# ─── Class Balance Chart ──────────────────────────────────────────────────────

def save_balance_chart(before: dict, after: dict, out_path: Path):
    classes = sorted(set(before) | set(after))
    b = [before.get(c, 0) for c in classes]
    a = [after.get(c,  0) for c in classes]

    x = np.arange(len(classes))
    w = 0.38

    fig, ax = plt.subplots(figsize=(max(5, len(classes) * 1.4), 4))
    ax.bar(x - w / 2, b, w, label="Before (real only)",   color="#4a90ff")
    ax.bar(x + w / 2, a, w, label="After (real + synth)", color="#1e4fc0")

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution: Before vs After augmentation",
                 fontsize=12, fontweight="bold")
    ax.legend()
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return str(out_path)