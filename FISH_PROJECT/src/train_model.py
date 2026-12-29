"""Training: preprocess -> pretrained CNN features -> scaler -> selected projection -> SVM.

Data rules enforced here
* Only train/ images are used for fitting. Test/ labels are never read.
* Test IMAGES are used for one thing only: removing train images that are
  identical / near-identical to a Test image (otherwise the final exam would
  contain questions the model already saw).
* Scaler, PCA and SVM are fitted on the training subset only.
* The validation subset (near-duplicate groups kept together) selects the model.
"""
from __future__ import annotations

import csv
import json
import platform
import random
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score

from src import config
from src.dataset_loader import (cluster_near_duplicates, find_train_records_overlapping_test,
                                get_class_names, load_split, stratified_group_split,
                                verify_class_folders_match)
from src.feature_extractor import FEATURE_DIM, FeatureExtractor, cached_features
from src.pca_model import fit_projection, fit_scaler, save_transformers
from src.svm_model import (best_result, build_reference_stats, fit_final_svm,
                           predict_with_scores, save_svm, svm_params_from_result, tune_svm)


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _save_split_chart(class_names, y_train, y_val) -> None:
    idx = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(idx - 0.2, np.bincount(y_train, minlength=len(class_names)), 0.4, label="train subset")
    ax.barh(idx + 0.2, np.bincount(y_val, minlength=len(class_names)), 0.4, label="validation subset")
    ax.set_yticks(idx)
    ax.set_yticklabels(class_names)
    ax.invert_yaxis()
    ax.set_xlabel("Images")
    ax.set_title("Stratified train / validation split")
    ax.legend()
    fig.tight_layout()
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.CHARTS_DIR / "train_val_split.png", dpi=150)
    plt.close(fig)


def _save_tuning_outputs(results) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "tuning_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    top = results[:12]
    labels = [f"PCA {r['pca_variance'] if r['pca_variance'] else 'off'} | {r['kernel']} "
              f"C={r['C']} g={r['gamma']}" for r in top]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(range(len(top)), [r["val_macro_f1"] for r in top])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    lo = min(r["val_macro_f1"] for r in top)
    ax.set_xlim(max(0.0, lo - 0.05), 1.0)
    ax.set_xlabel("Validation macro-F1")
    ax.set_title("Top 12 configurations (validation subset)")
    fig.tight_layout()
    fig.savefig(config.CHARTS_DIR / "tuning_results.png", dpi=150)
    plt.close(fig)


def run_training(keep_overlap: bool = False, backbone: str = "EfficientNetB0") -> dict:
    set_seed()
    class_names = get_class_names()
    verify_class_folders_match()
    print(f"Classes ({len(class_names)}): {class_names}")

    # 1. Load train images (skips unreadable files) -------------------------
    records, labels, scan = load_split(config.TRAIN_DIR, class_names)
    print(f"Train images found: {len(records)}  (unsupported: {len(scan.unsupported)}, "
          f"corrupted: {len(scan.corrupted)})")
    test_records, _, _ = load_split(config.TEST_DIR, class_names)  # images only, for overlap check

    # 2. Remove train images that also appear in Test ------------------------
    overlap_idx = find_train_records_overlapping_test(records, test_records)
    print(f"Train images identical/near-identical to a Test image: {len(overlap_idx)}")
    if len(overlap_idx) and not keep_overlap:
        keep = np.setdiff1d(np.arange(len(records)), overlap_idx)
        records = [records[i] for i in keep]
        labels = labels[keep]
        print(f"  -> removed them from training. Remaining train images: {len(records)}")
    elif len(overlap_idx):
        print("  -> --keep-overlap set: Test results will NOT be trustworthy.")
    if np.bincount(labels, minlength=len(class_names)).min() < 10:
        raise RuntimeError("A class has fewer than 10 usable training images; cannot train.")

    # 3. Group-aware stratified split ---------------------------------------
    groups = cluster_near_duplicates(records)
    train_idx, val_idx = stratified_group_split(labels, groups)
    y_train, y_val = labels[train_idx], labels[val_idx]
    print(f"Split -> train subset: {len(train_idx)}, validation subset: {len(val_idx)}")
    _save_split_chart(class_names, y_train, y_val)

    # 4. CNN features ---------------------------------------------------------
    print(f"Loading {backbone} (ImageNet weights) ...")
    extractor = FeatureExtractor(backbone=backbone)
    feats, ok = cached_features(extractor, [r.path for r in records],
                                "train_features_overlap_kept" if keep_overlap
                                else "train_features")
    if not ok.all():  # unreadable files are dropped consistently
        keep = np.where(ok)[0]
        records, labels, groups = [records[i] for i in keep], labels[keep], groups[keep]
        train_idx, val_idx = stratified_group_split(labels, groups)
        y_train, y_val = labels[train_idx], labels[val_idx]
    x_train_raw, x_val_raw = feats[train_idx], feats[val_idx]
    flipped, flipped_ok = cached_features(
        extractor, [r.path for r in records],
        f"train_features_{backbone.lower()}_horizontal_flip", augmentation="horizontal_flip")
    if not flipped_ok.all():
        raise RuntimeError("Augmented feature extraction did not return every training image.")
    x_train_aug_raw = flipped[train_idx]

    # 5. Scaler fitted on train subset only ----------------------------------
    scaler = fit_scaler(np.concatenate([x_train_raw, x_train_aug_raw]))
    x_train = np.concatenate([scaler.transform(x_train_raw), scaler.transform(x_train_aug_raw)])
    x_val = scaler.transform(x_val_raw)
    y_train_aug = np.concatenate([y_train, y_train])

    # 6. Tune on validation ---------------------------------------------------
    print("Tuning PCA + SVM on the validation subset ...")
    results = tune_svm(x_train, y_train_aug, x_val, y_val)
    _save_tuning_outputs(results)
    best_main = results[0]
    best_alternative = best_result(results, with_pca=best_main["pca_variance"] is None)
    print(f"Selected model  : {best_main}")
    print(f"Alternative     : {best_alternative}")

    # 7. Record honest validation performance, then refit on all eligible data.
    # The validation subset selects hyperparameters; it should still contribute
    # to the final model after that selection is complete.
    pca_val = fit_projection(x_train, best_main["pca_variance"])
    xt_val_red = pca_val.transform(x_train)
    xv_val_red = pca_val.transform(x_val)
    svm_val = fit_final_svm(xt_val_red, y_train_aug,
                            svm_params_from_result(best_main), probability=True)

    pred, _, _ = predict_with_scores(scaler, pca_val, svm_val, x_val_raw)
    val_acc = float(accuracy_score(y_val, pred))
    val_f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
    print(f"Final model on validation subset: accuracy={val_acc:.4f}, macro-F1={val_f1:.4f}")

    reference = build_reference_stats(x_train, xt_val_red, y_train_aug,
                                      xv_val_red, class_names)

    # Refit scaler, PCA, and classifiers on every eligible training image.
    # Test labels are never involved in this step.
    x_fit_raw = feats
    y_fit = np.concatenate([labels, labels])
    x_fit_aug_raw = flipped
    scaler = fit_scaler(np.concatenate([x_fit_raw, x_fit_aug_raw]))
    x_fit = np.concatenate([scaler.transform(x_fit_raw), scaler.transform(x_fit_aug_raw)])
    pca = fit_projection(x_fit, best_main["pca_variance"])
    x_fit_red = pca.transform(x_fit)
    svm = fit_final_svm(x_fit_red, y_fit, svm_params_from_result(best_main), probability=True)
    if best_alternative["pca_variance"] is None:
        baseline_projection = None
        x_alternative = x_fit
    else:
        baseline_projection = fit_projection(x_fit, best_alternative["pca_variance"])
        x_alternative = baseline_projection.transform(x_fit)
    baseline = fit_final_svm(x_alternative, y_fit,
                             svm_params_from_result(best_alternative), probability=False)

    # Keep the OOD cutoff based on held-out validation distances, while updating
    # reference points and class centroids to match the final fitted model.
    x_val_final_red = pca.transform(scaler.transform(x_val_raw))
    final_reference = build_reference_stats(x_fit, x_fit_red, y_fit,
                                            x_val_final_red, class_names)
    final_reference["ood_threshold"] = reference["ood_threshold"]
    final_reference["val_nn_distance_median"] = reference["val_nn_distance_median"]
    reference = final_reference

    # 8. Save artifacts -------------------------------------------------------
    import joblib
    save_transformers(scaler, pca)
    save_svm(svm)
    save_svm(baseline, config.BASELINE_SVM_PATH)
    if baseline_projection is not None:
        import joblib
        joblib.dump(baseline_projection, config.BASELINE_PCA_PATH)
    elif config.BASELINE_PCA_PATH.exists():
        config.BASELINE_PCA_PATH.unlink()
    joblib.dump(reference, config.REFERENCE_PATH)
    config.CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    import tensorflow as tf
    metadata = {
        "model_version": config.MODEL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline": f"image -> backbone-specific preprocessing -> {backbone} GAP(1280) "
                    "-> original + horizontal-flip augmentation -> StandardScaler -> "
                    f"{'PCA' if best_main['pca_variance'] is not None else 'SVM'}",
        "cnn": {"name": backbone, "weights": extractor.weights,
                "feature_dim": FEATURE_DIM, "image_size": list(config.IMAGE_SIZE),
                "note": "Pretrained on ImageNet, used as a fixed feature extractor; "
                        "not trained to diagnose fish diseases."},
        "seed": config.SEED,
        "augmentation": ["horizontal_flip"],
        "class_names": class_names,
        "data": {"n_train_subset": int(len(train_idx)), "n_validation_subset": int(len(val_idx)),
                 "n_final_fit_images": int(len(y_fit)),
                 "train_images_removed_for_test_overlap": 0 if keep_overlap else int(len(overlap_idx)),
                 "keep_overlap": keep_overlap},
        "pca": {"variance_target": best_main["pca_variance"],
                "n_components": int(pca.n_components_),
                "explained_variance": (float(pca.explained_variance_ratio_.sum())
                                        if hasattr(pca, "explained_variance_ratio_") else None)},
        "svm": {**svm_params_from_result(best_main), "probability": "Platt scaling (approximate)"},
        "validation_metrics_final_model": {"accuracy": val_acc, "macro_f1": val_f1},
        "selected_validation_model": best_main,
        "alternative_validation_model": best_alternative,
        "ood_threshold": reference["ood_threshold"],
        "low_confidence_threshold": config.LOW_CONFIDENCE_THRESHOLD,
        "library_versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                             "scikit-learn": sklearn.__version__, "numpy": np.__version__},
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved artifacts to {config.MODELS_DIR}")
    print("Next: python main.py evaluate")
    return metadata
