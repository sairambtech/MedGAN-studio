from __future__ import annotations
import zipfile, io, csv
from pathlib import Path

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def detect_and_convert(zip_bytes: bytes) -> tuple[bytes, str, int]:
    """
    Returns: (converted_zip_bytes, detected_format, image_count)
    """
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    names = zf.namelist()

    rows: list[dict] = []
    img_entries: list[str] = []

    # ── Detect format ─────────────────────────────────────────────────────────

    # Already has labels.csv → nothing to do
    has_labels = any(n.endswith("labels.csv") for n in names)

    # YOLO format: has a labels/ or label/ folder with .txt files
    yolo_txts = [n for n in names if "/labels/" in n and n.endswith(".txt") and "classes" not in n]

    # Folder-per-class: images inside named subfolders (class/img.jpg)
    folder_imgs = [n for n in names if n.count("/") >= 1 and Path(n).suffix.lower() in SUPPORTED]

    # Flat images: all images in root or single images/ folder
    flat_imgs = [n for n in names if Path(n).suffix.lower() in SUPPORTED]

    detected_format = "unknown"
    rows = []

    if has_labels:
        detected_format = "already_labeled"
        # just pass through as-is
        out_buf = io.BytesIO(zip_bytes)
        count = len(flat_imgs)
        return out_buf.getvalue(), detected_format, count

    elif yolo_txts:
        detected_format = "yolo"
        # Read classes.txt if present
        classes_map: dict[int, str] = {}
        classes_candidates = [n for n in names if "classes.txt" in n or "obj.names" in n]
        if classes_candidates:
            raw = zf.read(classes_candidates[0]).decode("utf-8", errors="ignore")
            for i, line in enumerate(raw.strip().splitlines()):
                classes_map[i] = line.strip()

        for txt_entry in yolo_txts:
            img_name = None
            for ext in [".jpg", ".jpeg", ".png"]:
                candidate = txt_entry.replace("/labels/", "/images/").replace(".txt", ext)
                if candidate in names:
                    img_name = candidate
                    break
            if img_name is None:
                continue
            try:
                content = zf.read(txt_entry).decode("utf-8", errors="ignore").strip()
                first_line = content.splitlines()[0] if content else ""
                class_id = int(first_line.split()[0]) if first_line else 0
                label = classes_map.get(class_id, f"class_{class_id}")
            except Exception:
                label = "unknown"
            rows.append({"image_name": Path(img_name).name, "class_label": label})
            img_entries.append(img_name)

    elif folder_imgs:
        detected_format = "folder_per_class"
        seen = set()
        for entry in folder_imgs:
            parts = entry.replace("\\", "/").split("/")
            # skip if root-level (no class folder)
            if len(parts) < 2:
                continue
            # class name is the immediate parent folder
            class_name = parts[-2]
            img_name = parts[-1]
            if img_name in seen:
                img_name = f"{class_name}_{img_name}"
            seen.add(img_name)
            rows.append({"image_name": img_name, "class_label": class_name})
            img_entries.append(entry)

    else:
        detected_format = "flat_unlabeled"
        for entry in flat_imgs:
            img_name = Path(entry).name
            rows.append({"image_name": img_name, "class_label": "unlabeled"})
            img_entries.append(entry)

    if not rows:
        raise ValueError("No images found in ZIP.")

    # ── Build new ZIP ─────────────────────────────────────────────────────────
    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as out_zf:
        for entry in img_entries:
            out_zf.writestr(f"images/{Path(entry).name}", zf.read(entry))

        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=["image_name", "class_label"])
        writer.writeheader()
        writer.writerows(rows)
        out_zf.writestr("labels.csv", csv_buf.getvalue())

    zf.close()
    return out_buf.getvalue(), detected_format, len(rows)