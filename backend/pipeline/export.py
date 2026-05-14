import json
import shutil
import time
from pathlib import Path
import pandas as pd


def build_export_zip(
    export_dir, real_df, synth_df, synth_root,
    metrics, preview_paths, modality_name="xray"
):
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    pkg = export_dir / f"medgan_export_{modality_name}_{int(time.time())}"
    if pkg.exists():
        shutil.rmtree(pkg)

    (pkg / "synthetic_images").mkdir(parents=True, exist_ok=True)
    (pkg / "previews").mkdir(parents=True, exist_ok=True)

    # ── Copy synthetic images ────────────────────────────────────────────────
    new_rows = []
    for _, r in synth_df.iterrows():
        src      = Path(r["path"])
        dst_name = f"{r['class_label']}__{src.name}"
        dst      = pkg / "synthetic_images" / dst_name
        try:
            shutil.copy2(src, dst)
            new_rows.append({
                "image_name":  f"synthetic_images/{dst_name}",
                "class_label": r["class_label"],
                "source":      "synthetic",
            })
        except Exception:
            pass

    # ── Merged labels.csv (real + synthetic) ────────────────────────────────
    real_rows = [
        {"image_name": r["image_name"], "class_label": r["class_label"], "source": "real"}
        for _, r in real_df.iterrows()
    ]
    pd.DataFrame(real_rows + new_rows).to_csv(pkg / "labels.csv", index=False)

    # ── Summary report ───────────────────────────────────────────────────────
    pd.DataFrame([{
        "modality":               modality_name,
        "n_real":                 len(real_df),
        "n_synthetic":            len(synth_df),
        "ssim_mean":              metrics.get("ssim_mean"),
        "near_duplicate_rate":    metrics.get("near_duplicate_rate"),
        "proxy_fid":              metrics.get("proxy_fid"),
        "quality_score":          metrics.get("quality_score"),
        "classifier_real_only":   metrics.get("classifier_real_only"),
        "classifier_real_plus_synth": metrics.get("classifier_real_plus_synth"),
    }]).to_csv(pkg / "summary_report.csv", index=False)

    # ── metrics.json ─────────────────────────────────────────────────────────
    with open(pkg / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # ── Preview images ───────────────────────────────────────────────────────
    for p in (preview_paths or []):
        if p and Path(p).exists():
            shutil.copy2(p, pkg / "previews" / Path(p).name)

    # ── Zip it all up ────────────────────────────────────────────────────────
    zip_path = shutil.make_archive(str(pkg), "zip", root_dir=pkg)
    return zip_path