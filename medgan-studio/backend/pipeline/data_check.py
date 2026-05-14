from __future__ import annotations
import zipfile, io, struct
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from PIL import Image

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_gray(im: Image.Image, size: int = 64) -> np.ndarray:
    return np.asarray(
        im.convert("L").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0


def _phash(arr: np.ndarray, hs: int = 16) -> np.ndarray:
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a, "L").resize((hs + 1, hs), Image.Resampling.BILINEAR)
    px = np.asarray(im, dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).flatten()


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


# ── main checker ──────────────────────────────────────────────────────────────

def check_zip(zip_path: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": False,
        "score": 0,
        "errors": [],
        "warnings": [],
        "structure": {},
        "stats": {},
        "classes": {},
        "image_quality": {},
        "duplicates": {},
        "per_class_brightness": {},
        "sample_names": [],
    }

    # ── 1. open zip ───────────────────────────────────────────────────────────
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except Exception as e:
        result["errors"].append(f"Cannot open ZIP: {e}")
        return result

    names = zf.namelist()

    # ── 2. structure check ────────────────────────────────────────────────────
    has_images_dir = any(
        n.split("/")[1] == "images" if n.count("/") >= 1 else n == "images/"
        for n in names
    ) or any("images/" in n for n in names)

    csv_candidates = [n for n in names if n.endswith("labels.csv")]
    has_labels_csv = len(csv_candidates) > 0

    result["structure"] = {
        "has_images_folder": has_images_dir,
        "has_labels_csv":    has_labels_csv,
        "total_zip_entries": len(names),
    }

    if not has_images_dir:
        result["errors"].append("Missing 'images/' folder inside ZIP.")
    if not has_labels_csv:
        result["errors"].append("Missing 'labels.csv' inside ZIP.")
    if result["errors"]:
        return result

    # ── 3. read labels.csv ────────────────────────────────────────────────────
    try:
        csv_bytes = zf.read(csv_candidates[0])
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as e:
        result["errors"].append(f"Cannot read labels.csv: {e}")
        return result

    if not {"image_name", "class_label"}.issubset(df.columns):
        result["errors"].append("labels.csv must have 'image_name' and 'class_label' columns.")
        return result

    df = df.dropna(subset=["image_name", "class_label"]).copy()
    df["class_label"] = df["class_label"].astype(str).str.strip()

    # ── 4. image entries in zip ───────────────────────────────────────────────
    img_entries = {
        Path(n).name: n for n in names
        if Path(n).suffix.lower() in SUPPORTED and "images/" in n
    }

    total_csv    = len(df)
    missing      = []
    corrupted    = []
    unsupported  = []
    valid_rows   = []
    resolutions  = []
    modes        = []
    brightnesses: dict[str, list[float]] = {}
    contrasts:    list[float] = []
    hashes:       list[np.ndarray] = []
    file_sizes:   list[int] = []

    for _, row in df.iterrows():
        fname = str(row["image_name"])
        cls   = str(row["class_label"])
        ext   = Path(fname).suffix.lower()
        entry = img_entries.get(Path(fname).name)

        if entry is None:
            missing.append(fname)
            continue
        if ext not in SUPPORTED:
            unsupported.append(fname)
            continue
        try:
            raw = zf.read(entry)
            file_sizes.append(len(raw))
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                resolutions.append((w, h))
                modes.append(im.mode)
                arr = _load_gray(im)
                brightnesses.setdefault(cls, []).append(float(arr.mean()))
                contrasts.append(float(arr.std()))
                hashes.append(_phash(arr))
            valid_rows.append(row)
        except Exception:
            corrupted.append(fname)

    zf.close()

    if not valid_rows:
        result["errors"].append("No valid images found in ZIP.")
        return result

    valid_df = pd.DataFrame(valid_rows)
    n_valid  = len(valid_df)

    # ── 5. class distribution ─────────────────────────────────────────────────
    class_dist = valid_df["class_label"].value_counts().to_dict()
    counts     = list(class_dist.values())
    imbalance  = max(counts) / max(min(counts), 1) if counts else 1

    if len(class_dist) < 2:
        result["warnings"].append("Only 1 class detected — GAN needs ≥2 classes.")
    if imbalance > 5:
        result["warnings"].append(f"Class imbalance ratio {imbalance:.1f}× — consider balancing.")
    if n_valid < 50:
        result["warnings"].append(f"Only {n_valid} valid images — GAN quality may be low. Recommend ≥200.")

    # ── 6. resolution stats ───────────────────────────────────────────────────
    ws = [r[0] for r in resolutions]
    hs = [r[1] for r in resolutions]
    mixed_res = len(set(resolutions)) > 5

    # ── 7. near-duplicates ────────────────────────────────────────────────────
    dup_count = 0
    THRESH    = 8
    for i in range(len(hashes)):
        for j in range(i + 1, min(i + 50, len(hashes))):
            if _hamming(hashes[i], hashes[j]) <= THRESH:
                dup_count += 1

    dup_rate = dup_count / max(n_valid, 1)
    if dup_rate > 0.1:
        result["warnings"].append(f"High near-duplicate rate ({dup_rate*100:.1f}%) detected.")

    # ── 8. brightness per class ───────────────────────────────────────────────
    per_class_brightness = {
        cls: round(float(np.mean(vals)), 4)
        for cls, vals in brightnesses.items()
    }

    # ── 9. scoring ────────────────────────────────────────────────────────────
    score = 100.0

    # structure
    if missing:      score -= min(len(missing) / total_csv * 30, 20)
    if corrupted:    score -= min(len(corrupted) / total_csv * 30, 15)
    if unsupported:  score -= 5

    # size
    if n_valid < 50:   score -= 25
    elif n_valid < 100: score -= 15
    elif n_valid < 200: score -= 8

    # balance
    if imbalance > 10: score -= 20
    elif imbalance > 5: score -= 10
    elif imbalance > 2: score -= 5

    # duplicates
    score -= min(dup_rate * 100, 15)

    # resolution
    if mixed_res: score -= 5

    # brightness uniformity
    all_bright = [v for vals in brightnesses.values() for v in vals]
    bright_std = float(np.std(all_bright)) if all_bright else 0
    if bright_std > 0.3: score -= 5

    score = max(0.0, min(100.0, score))

    # grade
    if score >= 85:   grade = "Excellent ✅"
    elif score >= 70: grade = "Good 🟢"
    elif score >= 50: grade = "Fair 🟡"
    else:             grade = "Poor 🔴"

    # ── 10. assemble result ───────────────────────────────────────────────────
    result.update({
        "ok":    True,
        "score": round(score, 1),
        "grade": grade,
        "structure": {
            **result["structure"],
            "csv_rows":        total_csv,
            "missing_files":   len(missing),
            "corrupted":       len(corrupted),
            "unsupported":     len(unsupported),
        },
        "stats": {
            "total_csv_rows":  total_csv,
            "valid_images":    n_valid,
            "missing":         len(missing),
            "corrupted":       len(corrupted),
            "unsupported":     len(unsupported),
            "avg_width":       round(float(np.mean(ws)), 1) if ws else 0,
            "avg_height":      round(float(np.mean(hs)), 1) if hs else 0,
            "mixed_resolution":mixed_res,
            "color_modes":     list(set(modes)),
            "avg_file_kb":     round(float(np.mean(file_sizes)) / 1024, 1) if file_sizes else 0,
        },
        "classes": {
            "distribution":    class_dist,
            "imbalance_ratio": round(imbalance, 2),
            "n_classes":       len(class_dist),
        },
        "image_quality": {
            "avg_brightness":  round(float(np.mean(all_bright)), 4) if all_bright else 0,
            "brightness_std":  round(bright_std, 4),
            "avg_contrast":    round(float(np.mean(contrasts)), 4) if contrasts else 0,
        },
        "duplicates": {
            "near_dup_count":  dup_count,
            "near_dup_rate":   round(dup_rate, 4),
        },
        "per_class_brightness": per_class_brightness,
        "sample_names":         valid_df["image_name"].head(6).tolist(),
        "missing_list":         missing[:10],
        "corrupted_list":       corrupted[:10],
    })

    return result