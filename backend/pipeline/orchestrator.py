import traceback
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from .config import SUBDIRS, SEED
from .dataset import (extract_zip, find_dataset_root, validate_dataset,
                      build_demo_dataset, preprocess_dataset)
from .train import train_cgan
from .generate import allocate_synth_per_class, generate_synthetic
from .metrics import near_duplicate_and_ssim, proxy_fid, quality_score
from .classifier import train_classifier, eval_classifier
from .visualize import save_sample_grid, save_balance_chart
from .export import build_export_zip


def run_pipeline(
    zip_path, epochs, batch_size, latent_dim,
    synthetic_count, modality_name, use_demo,
    log_callback=None, cancel_flag=None,
):
    logs = []

    def log(msg):
        logs.append(msg)
        if log_callback:
            log_callback(msg)
        print(msg)

    try:
        # ── Step 1 : Acquire dataset ─────────────────────────────────────────
        if use_demo or not zip_path:
            log("Using built-in demo dataset.")
            ds_root = build_demo_dataset(SUBDIRS["raw"] / "demodataset")
        else:
            log(f"Extracting ZIP: {zip_path}")
            extracted = extract_zip(Path(zip_path), SUBDIRS["raw"])
            ds_root   = find_dataset_root(extracted)
            if ds_root is None:
                raise RuntimeError("Could not find images/ + labels.csv inside ZIP.")

        # ── Step 2 : Validate ────────────────────────────────────────────────
        log("Validating dataset...")
        rep = validate_dataset(ds_root)
        if not rep["ok"]:
            raise RuntimeError("Validation failed: " + "; ".join(rep["errors"]))
        for w in rep["warnings"]:
            log(f"⚠️  {w}")
        log(f"  valid images : {rep['n_valid_images']}")
        log(f"  classes      : {rep['class_distribution']}")

        valid_df   = rep["_valid_df"]
        raw_images = Path(rep["_images_dir"])

        # ── Step 3 : Preprocess ──────────────────────────────────────────────
        log("Preprocessing (grayscale 256×256)...")
        proc_dir            = SUBDIRS["processed"] / modality_name
        proc_df, proc_root  = preprocess_dataset(valid_df, raw_images, proc_dir)
        proc_images         = proc_root / "images"
        log(f"  processed {len(proc_df)} images → {proc_images}")

        # ── Step 4 : Class map + train/test split ────────────────────────────
        classes       = sorted(proc_df["class_label"].unique().tolist())
        class_to_idx  = {c: i for i, c in enumerate(classes)}
        strat = proc_df["class_label"] if proc_df["class_label"].value_counts().min() >= 2 else None
        train_real, test_real = train_test_split(
            proc_df, test_size=0.2, stratify=strat, random_state=SEED
        )
        train_real = train_real.reset_index(drop=True)
        test_real  = test_real.reset_index(drop=True)
        log(f"  train={len(train_real)}  test={len(test_real)}")

        # ── Step 5 : Train GAN ───────────────────────────────────────────────
        log(f"Training cGAN (epochs={epochs}, batch={batch_size}, latent={latent_dim})...")
        ckpt_dir   = SUBDIRS["checkpoints"] / modality_name
        sample_dir = SUBDIRS["samples"]     / modality_name
        G, D, history = train_cgan(
            train_real, proc_images, class_to_idx,
            epochs=epochs, batch_size=batch_size,
            latent_dim=latent_dim,
            ckpt_dir=ckpt_dir, sample_dir=sample_dir,
            log_callback=log, cancel_flag=cancel_flag,
        )

        # ── Step 6 : Generate synthetics ────────────────────────────────────
        before_counts = train_real["class_label"].value_counts().to_dict()
        alloc         = allocate_synth_per_class(before_counts, synthetic_count)
        log(f"Generating synthetics — allocation: {alloc}")
        synth_root = SUBDIRS["samples"] / modality_name / "synthetic"
        synth_df   = generate_synthetic(
            G, class_to_idx, alloc, latent_dim, synth_root, log_callback=log
        )

        # ── Step 7 : Quality metrics ─────────────────────────────────────────
        log("Computing quality metrics...")
        real_paths  = [str(proc_images / r["image_name"]) for _, r in train_real.head(200).iterrows()]
        synth_paths = synth_df["path"].head(200).tolist()
        ssim_df     = near_duplicate_and_ssim(real_paths, synth_paths)
        ssim_mean   = float(ssim_df["ssim"].dropna().mean()) if len(ssim_df) else 0.0
        near_dup_r  = float(ssim_df["near_duplicate"].mean()) if len(ssim_df) else 0.0
        fid_val     = proxy_fid(real_paths, synth_paths)
        q_score     = quality_score(ssim_mean, near_dup_r, fid_val)
        after_counts = {**before_counts}
        for c, n in alloc.items():
            after_counts[c] = after_counts.get(c, 0) + n
        log(f"  SSIM={ssim_mean:.3f} | near-dup={near_dup_r:.3f} | FID={fid_val:.2f} | QScore={q_score}")

        # ── Step 8 : Downstream classifiers ─────────────────────────────────
        log("Training downstream classifiers...")
        images_dir_map = {"real": proc_images, "synth": synth_root}

        df_real_only = train_real.assign(source="real")
        clf_a  = train_classifier(df_real_only, images_dir_map, class_to_idx,
                                   epochs=5, batch_size=batch_size, log_callback=log)
        eval_a = eval_classifier(clf_a, test_real, proc_images, class_to_idx)

        synth_for_train = synth_df.assign(source="synth")
        df_combined     = pd.concat([df_real_only, synth_for_train], ignore_index=True)
        clf_b  = train_classifier(df_combined, images_dir_map, class_to_idx,
                                   epochs=5, batch_size=batch_size, log_callback=log)
        eval_b = eval_classifier(clf_b, test_real, proc_images, class_to_idx)
        log(f"  real-only acc={eval_a['accuracy']:.3f} | real+synth acc={eval_b['accuracy']:.3f}")

        # ── Step 9 : Visualize ───────────────────────────────────────────────
        log("Rendering visualizations...")
        reports = SUBDIRS["reports"]
        real_preview  = save_sample_grid(
            [str(proc_images / r["image_name"]) for _, r in train_real.head(16).iterrows()],
            reports / f"{modality_name}_real.png", title="Real preprocessed samples"
        )
        synth_preview = save_sample_grid(
            synth_df["path"].head(16).tolist(),
            reports / f"{modality_name}_synth.png", title="Synthetic samples"
        )
        balance_chart = save_balance_chart(
            before_counts, after_counts,
            reports / f"{modality_name}_balance.png"
        )

        # ── Metrics dict ─────────────────────────────────────────────────────
        metrics_dict = {
            "modality":                   modality_name,
            "epochs":                     epochs,
            "n_real_train":               len(train_real),
            "n_real_test":                len(test_real),
            "n_synthetic":                len(synth_df),
            "class_distribution_before":  before_counts,
            "class_distribution_after":   after_counts,
            "ssim_mean":                  ssim_mean,
            "near_duplicate_rate":        near_dup_r,
            "proxy_fid":                  fid_val,
            "quality_score":              q_score,
            "classifier_real_only":       eval_a,
            "classifier_real_plus_synth": eval_b,
        }

        metrics_table = pd.DataFrame([
            {"metric": "n_real_train",          "value": len(train_real)},
            {"metric": "n_real_test",           "value": len(test_real)},
            {"metric": "n_synthetic",           "value": len(synth_df)},
            {"metric": "ssim_mean",             "value": round(ssim_mean, 4)},
            {"metric": "near_duplicate_rate",   "value": round(near_dup_r, 4)},
            {"metric": "proxy_fid",             "value": round(fid_val, 3)},
            {"metric": "quality_score",         "value": q_score},
            {"metric": "acc_real_only",         "value": round(eval_a["accuracy"], 4)},
            {"metric": "acc_real_plus_synth",   "value": round(eval_b["accuracy"], 4)},
            {"metric": "auroc_real_only",       "value": round(eval_a["auroc"], 4) if eval_a["auroc"] == eval_a["auroc"] else "N/A"},
            {"metric": "auroc_real_plus_synth", "value": round(eval_b["auroc"], 4) if eval_b["auroc"] == eval_b["auroc"] else "N/A"},
        ])

        # ── Step 10 : Export ZIP ─────────────────────────────────────────────
        log("Building export ZIP...")
        zip_out = build_export_zip(
            SUBDIRS["exports"], train_real, synth_df, synth_root,
            metrics_dict, [real_preview, synth_preview, balance_chart],
            modality_name=modality_name,
        )
        log(f"✅ Done! Export saved → {zip_out}")

        return {
            "logs":          "\n".join(logs),
            "gallery_real":  [str(proc_images / r["image_name"]) for _, r in train_real.head(12).iterrows()],
            "gallery_synth": synth_df["path"].head(12).tolist(),
            "balance_chart": balance_chart,
            "real_preview":  real_preview,
            "synth_preview": synth_preview,
            "metrics_table": metrics_table,
            "metrics_dict":  metrics_dict,
            "export_zip":    zip_out,
        }

    except Exception as e:
        tb = traceback.format_exc()
        log(f"❌ Pipeline failed: {e}")
        log(tb)
        return {
            "logs":          "\n".join(logs),
            "gallery_real":  [], "gallery_synth": [],
            "balance_chart": None, "real_preview": None, "synth_preview": None,
            "metrics_table": pd.DataFrame([{"metric": "error", "value": str(e)}]),
            "metrics_dict":  {"error": str(e)},
            "export_zip":    None,
        }