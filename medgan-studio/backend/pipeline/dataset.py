import shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from .config import IMG_SIZE, SUPPORTED_EXTS, SEED

def _force_remove(path: Path) -> None:
    """Recursively delete a directory tree — works on OneDrive/read-only files."""
    import stat
    for child in path.iterdir():
        if child.is_dir():
            _force_remove(child)
        else:
            try:
                child.chmod(stat.S_IWRITE)
                child.unlink()
            except Exception:
                pass
    try:
        path.chmod(stat.S_IWRITE)
        path.rmdir()
    except Exception:
        pass
# ─── ZIP Extraction ───────────────────────────────────────────────────────────

def extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    out_dir = dest / Path(zip_path).stem
    if out_dir.exists():
        _force_remove(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return out_dir


def find_dataset_root(extracted_dir: Path):
    candidates = [extracted_dir, *extracted_dir.iterdir()] if extracted_dir.exists() else []
    for c in candidates:
        if not c.is_dir(): continue
        if (c / "images").is_dir() and (c / "labels.csv").is_file():
            return c
    for p in extracted_dir.rglob("labels.csv"):
        if (p.parent / "images").is_dir():
            return p.parent
    return None


# ─── Validation ───────────────────────────────────────────────────────────────

def validate_dataset(ds_root: Path):
    report = {
        "ok": False, "errors": [], "warnings": [],
        "n_rows": 0, "n_valid_images": 0,
        "missing_files": [], "unsupported": [], "corrupted": [],
        "missing_labels": 0, "duplicate_filenames": [],
        "class_distribution": {},
    }
    if ds_root is None or not ds_root.exists():
        report["errors"].append("Could not locate dataset root.")
        return report
    try:
        df = pd.read_csv(ds_root / "labels.csv")
    except Exception as e:
        report["errors"].append(f"Failed to read labels.csv: {e}")
        return report
    needed = {"image_name", "class_label"}
    if not needed.issubset(df.columns):
        report["errors"].append(f"labels.csv missing columns; need {needed}")
        return report
    report["n_rows"] = len(df)
    mask = df["class_label"].isna() | (df["class_label"].astype(str).str.strip() == "")
    report["missing_labels"] = int(mask.sum())
    df = df[~mask].copy()
    df["class_label"] = df["class_label"].astype(str).str.strip()
    dup_mask = df["image_name"].duplicated(keep=False)
    report["duplicate_filenames"] = df.loc[dup_mask, "image_name"].unique().tolist()
    df = df.drop_duplicates(subset=["image_name"], keep="first").reset_index(drop=True)
    images_dir = ds_root / "images"
    valid_rows = []
    for _, row in df.iterrows():
        fn  = str(row["image_name"])
        fp  = images_dir / fn
        ext = Path(fn).suffix.lower()
        if not fp.exists():        report["missing_files"].append(fn); continue
        if ext not in SUPPORTED_EXTS: report["unsupported"].append(fn); continue
        try:
            with Image.open(fp) as im: im.verify()
        except Exception:
            report["corrupted"].append(fn); continue
        valid_rows.append(row)
    if not valid_rows:
        report["errors"].append("No valid images found.")
        return report
    valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    report["n_valid_images"]    = len(valid_df)
    report["class_distribution"] = valid_df["class_label"].value_counts().to_dict()
    classes = list(report["class_distribution"].keys())
    counts  = list(report["class_distribution"].values())
    if len(classes) < 2:
        report["warnings"].append("Only one class detected.")
    if counts and max(counts) / max(min(counts), 1) > 10:
        report["warnings"].append("Severe class imbalance (>10×).")
    report["ok"]          = True
    report["_valid_df"]   = valid_df
    report["_images_dir"] = str(images_dir)
    report["_labels_csv"] = str(ds_root / "labels.csv")
    report["_ds_root"]    = str(ds_root)
    return report


# ─── Demo Dataset ─────────────────────────────────────────────────────────────

def build_demo_dataset(out_dir: Path, n_per_class=40, classes=("normal", "pneumonia")):
    import random as _r
    import stat
    from PIL import ImageDraw

    out_dir    = Path(out_dir)
    images_dir = out_dir / "images"

    # ── force-delete old folder if exists ──
    if images_dir.exists():
        def _force_remove(path: Path) -> None:
            for child in path.iterdir():
                if child.is_dir():
                    _force_remove(child)
                else:
                    try:
                        child.chmod(stat.S_IWRITE)
                        child.unlink()
                    except Exception:
                        pass
            try:
                path.chmod(stat.S_IWRITE)
                path.rmdir()
            except Exception:
                pass
        _force_remove(images_dir)

    # ── create fresh folder ──
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    sz   = IMG_SIZE
    for cls in classes:
        for i in range(n_per_class):
            img  = Image.new("L", (sz, sz), 0)
            draw = ImageDraw.Draw(img)
            c    = _r.randint(50, 200)
            if cls == "normal":
                cx = _r.randint(sz // 4, 3 * sz // 4)
                cy = _r.randint(sz // 4, 3 * sz // 4)
                r  = _r.randint(sz // 8, sz // 4)
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
            else:
                tx = _r.randint(sz // 4, sz // 2)
                ty = _r.randint(sz // 4, sz // 2)
                sl = _r.randint(sz // 8, sz // 4)
                draw.rectangle((tx, ty, tx + sl, ty + sl), fill=c)
            noise = np.random.randint(-20, 20, (sz, sz), dtype=np.int16)
            arr   = np.clip(np.array(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
            img   = Image.fromarray(arr, "L")
            name  = f"{cls}_{i:04d}.png"
            img.save(images_dir / name)
            rows.append({"image_name": name, "class_label": cls})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "labels.csv", index=False)
    return out_dir


# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess_image(src: Path, dst: Path, size: int = IMG_SIZE):
    with Image.open(src) as im:
        im    = ImageOps.exif_transpose(im).convert("L")
        w, h  = im.size
        scale = size / max(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        im     = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
        canvas.save(dst, format="PNG")


def preprocess_dataset(valid_df: pd.DataFrame, images_dir: Path, processed_dir: Path):
    import stat

    def _force_remove(path: Path) -> None:
        for child in path.iterdir():
            if child.is_dir():
                _force_remove(child)
            else:
                try:
                    child.chmod(stat.S_IWRITE)
                    child.unlink()
                except Exception:
                    pass
        try:
            path.chmod(stat.S_IWRITE)
            path.rmdir()
        except Exception:
            pass

    processed_dir = Path(processed_dir)
    if processed_dir.exists():
        _force_remove(processed_dir)

    (processed_dir / "images").mkdir(parents=True, exist_ok=True)

    rows = []
    for _, row in valid_df.iterrows():
        src      = Path(images_dir) / row["image_name"]
        dst_name = Path(row["image_name"]).stem + ".png"
        dst      = processed_dir / "images" / dst_name
        try:
            preprocess_image(src, dst)
            rows.append({"image_name": dst_name, "class_label": row["class_label"]})
        except Exception as e:
            print(f"Skipping {src.name}: {e}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(processed_dir / "labels.csv", index=False)
    return out_df, processed_dir


# ─── PyTorch Dataset & DataLoader ─────────────────────────────────────────────

class MedXRayDataset(Dataset):
    def __init__(self, df, images_dir, class_to_idx, size=IMG_SIZE):
        self.df           = df.reset_index(drop=True)
        self.images_dir   = Path(images_dir)
        self.class_to_idx = class_to_idx
        self.tf = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.images_dir / row["image_name"]).convert("L")
        return self.tf(img), self.class_to_idx[row["class_label"]]


def make_loader(df, images_dir, class_to_idx, batch_size=32, shuffle=True):
    ds = MedXRayDataset(df, images_dir, class_to_idx)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=False, drop_last=shuffle)