# pyright: basic
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from typing import List, Any

from .config import IMG_SIZE


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_gray256(path: str) -> np.ndarray:
    arr = np.asarray(
        Image.open(path).convert("L").resize(
            (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    return arr / 255.0


def phash(arr: np.ndarray, hash_size: int = 16) -> np.ndarray:
    if arr.dtype != np.uint8:
        a: np.ndarray = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    else:
        a = arr.copy()
    im  = Image.fromarray(a, "L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    px = np.asarray(im, dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


# ─── SSIM + Near-duplicate ────────────────────────────────────────────────────

def near_duplicate_and_ssim(
    real_paths: List[str],
    synth_paths: List[str],
    dup_threshold: int = 8,
) -> pd.DataFrame:
    from skimage.metrics import structural_similarity as ssim_fn  # type: ignore

    real_arrs:   List[Any] = [load_gray256(p) for p in real_paths]
    real_hashes: List[Any] = [phash(a) for a in real_arrs]

    rows = []
    for sp in synth_paths:
        a_s = load_gray256(sp)
        h_s = phash(a_s)

        if not real_hashes:
            rows.append({
                "synth":          str(sp),
                "nearest_real":   None,
                "hamming":        None,
                "ssim":           None,
                "near_duplicate": False,
            })
            continue

        dists = np.array([hamming(h_s, h_r) for h_r in real_hashes])
        j     = int(np.argmin(dists))

        try:
            s = float(ssim_fn(  # type: ignore[call-arg]
                a_s, real_arrs[j], data_range=1.0
            ))
        except Exception:
            s = float("nan")

        rows.append({
            "synth":          str(sp),
            "nearest_real":   str(real_paths[j]),
            "hamming":        int(dists[j]),
            "ssim":           s,
            "near_duplicate": bool(dists[j] <= dup_threshold),
        })

    return pd.DataFrame(rows)


# ─── Proxy FID ────────────────────────────────────────────────────────────────

def proxy_fid(real_paths: List[str], synth_paths: List[str]) -> float:
    if len(real_paths) < 4 or len(synth_paths) < 4:
        return float("nan")

    import torch  # type: ignore
    from torchvision.models import resnet18, ResNet18_Weights  # type: ignore
    from torchvision import transforms as T  # type: ignore
    from .config import DEVICE

    net  = resnet18(weights=ResNet18_Weights.DEFAULT)
    body = torch.nn.Sequential(*list(net.children())[:-1]).to(DEVICE).eval()
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def extract(paths: List[str]) -> np.ndarray:
        all_f: List[Any] = []
        for p in paths:
            a = load_gray256(p)
            x = torch.from_numpy(a).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(DEVICE)
            with torch.no_grad():
                f = body(norm(x)).flatten(1).cpu().numpy()
            all_f.append(f)
        result: np.ndarray = np.concatenate(all_f, axis=0)
        return result

    fr = extract(real_paths)
    fs = extract(synth_paths)

    mu_r:  np.ndarray = fr.mean(0)
    mu_s:  np.ndarray = fs.mean(0)
    cov_r: np.ndarray = np.cov(fr, rowvar=False)
    cov_s: np.ndarray = np.cov(fs, rowvar=False)
    diff:  np.ndarray = mu_r - mu_s

    try:
        from scipy.linalg import sqrtm as scipy_sqrtm  # type: ignore
        raw: Any = scipy_sqrtm(cov_r @ cov_s)  # type: ignore[arg-type]
        covmean_c: np.ndarray = np.array(raw, dtype=np.complex128)
        if np.iscomplexobj(covmean_c):
            covmean: np.ndarray = np.real(covmean_c).astype(np.float64)
        else:
            covmean = covmean_c.astype(np.float64)
        fid = float(
            float(diff @ diff)
            + float(np.trace(cov_r + cov_s - 2.0 * covmean))
        )
        return fid
    except Exception:
        return float(
            float(diff @ diff)
            + float(np.trace(cov_r))
            + float(np.trace(cov_s))
        )


# ─── Quality Score ────────────────────────────────────────────────────────────

def quality_score(ssim_mean: float, near_dup_rate: float, fid: float) -> float:
    ssim_ok   = ssim_mean == ssim_mean          # False if NaN
    ssim_term = 1.0 - min(abs(ssim_mean - 0.5) / 0.5, 1.0) if ssim_ok else 0.0
    dup_term  = max(0.0, 1.0 - near_dup_rate)
    fid_norm  = fid if (fid == fid) else 1e6    # replace NaN with large value
    fid_term  = 1.0 / (1.0 + fid_norm / 50.0)
    return float(round(100.0 * (0.4 * ssim_term + 0.3 * dup_term + 0.3 * fid_term), 2))