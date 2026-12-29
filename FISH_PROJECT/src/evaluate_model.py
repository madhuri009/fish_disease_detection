"""Final evaluation on the untouched Test/ folder (run AFTER training)."""
from __future__ import annotations

import csv
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support)

from src import config
from src.dataset_loader import load_split
from src.feature_extractor import FeatureExtractor, cached_features
from src.predict import ModelNotTrainedError, missing_artifacts
from src.svm_model import predict_with_scores, validate_feature_dimensions


def _metrics(y_true, y_pred, class_names, model_name):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    rows = [{"model": model_name, "class": c, "precision": p[i], "recall": r[i],
             "f1": f[i], "support": int(s[i])} for i, c in enumerate(class_names)]
    for avg in ("macro", "weighted"):
        pa, ra, fa, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0)
        rows.append({"model": model_name, "class": f"{avg} avg", "precision": pa,
                     "recall": ra, "f1": fa, "support": int(len(y_true))})
    rows.append({"model": model_name, "class": "accuracy", "precision": "", "recall": "",
                 "f1": accuracy_score(y_true, y_pred), "support": int(len(y_true))})
    return rows


def _save_confusion(y_true, y_pred, class_names, title, out_name):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    short = [c if len(c) < 24 else c[:22] + "…" for c in class_names]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(short, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(short, fontsize=8)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.CHARTS_DIR / out_name, dpi=150)
    plt.close(fig)
    return cm


def run_evaluation() -> dict:
    missing = missing_artifacts()
    if missing:
        raise ModelNotTrainedError(
            "Model files are missing. Run training first:  python main.py train\n"
            "Missing: " + ", ".join(p.name for p in missing))

    class_names = json.loads(config.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    scaler, pca, svm = (joblib.load(config.SCALER_PATH), joblib.load(config.PCA_PATH),
                        joblib.load(config.SVM_PATH))
    baseline = joblib.load(config.BASELINE_SVM_PATH) if config.BASELINE_SVM_PATH.exists() else None
    baseline_projection = (joblib.load(config.BASELINE_PCA_PATH)
                           if config.BASELINE_PCA_PATH.exists() else None)
    validate_feature_dimensions(scaler, pca, svm)

    records, y_true, scan = load_split(config.TEST_DIR, class_names)
    print(f"Test images: {len(records)} (unsupported {len(scan.unsupported)}, "
          f"corrupted {len(scan.corrupted)})")
    extractor = FeatureExtractor(backbone=metadata["cnn"]["name"])
    if metadata["cnn"]["weights"] != extractor.weights:
        raise RuntimeError("CNN weights differ from training "
                           f"({metadata['cnn']['weights']} vs {extractor.weights}).")
    feats, ok = cached_features(extractor, [r.path for r in records],
                                f"test_features_{extractor.backbone.lower()}")
    y_true = y_true[ok]
    records = [r for r, k in zip(records, ok) if k]

    pred, proba, _ = predict_with_scores(scaler, pca, svm, feats)
    main_label = ("CNN + PCA + SVM (selected)" if metadata["pca"]["variance_target"] is not None
                  else "CNN + SVM (selected)")
    rows = _metrics(y_true, pred, class_names, main_label)
    cm = _save_confusion(y_true, pred, class_names, f"Confusion matrix: {main_label}",
                         "confusion_matrix.png")

    acc = float(accuracy_score(y_true, pred))
    summary = {"model_version": metadata["model_version"], "n_test_images": int(len(y_true)),
               "main_model_accuracy": acc,
               "confusion_matrix": cm.tolist(), "class_names": class_names}

    if baseline is not None:
        alternative = (baseline_projection.transform(scaler.transform(feats))
                       if baseline_projection is not None else scaler.transform(feats))
        base_pred = baseline.predict(alternative)
        rows += _metrics(y_true, base_pred, class_names, "CNN + SVM (alternate, comparison)")
        _save_confusion(y_true, base_pred, class_names, "Confusion matrix: alternate SVM",
                        "confusion_matrix_no_pca.png")
        summary["alternative_accuracy"] = float(accuracy_score(y_true, base_pred))

    # Reports -------------------------------------------------------------
    with open(config.EVALUATION_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(rows)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.PREDICTIONS_DIR / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true_class", "predicted_class", "confidence", "correct"])
        for r, t, p, pr in zip(records, y_true, pred, proba):
            writer.writerow([str(r.path.relative_to(config.ROOT_DIR)), class_names[t],
                             class_names[p], f"{pr.max():.4f}", int(t == p)])
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # Console -------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"TEST RESULTS  ({metadata['model_version']})")
    print("=" * 70)
    print(f"{'Class':<40}{'Prec':>8}{'Recall':>8}{'F1':>8}{'Support':>9}")
    for r in rows:
        if r["model"] == main_label:
            fmt = lambda v: f"{v:.3f}" if v != "" else "     "
            print(f"{r['class']:<40}{fmt(r['precision']):>8}{fmt(r['recall']):>8}"
                  f"{fmt(r['f1']):>8}{r['support']:>9}")
    if "alternative_accuracy" in summary:
        print(f"\nComparison -> selected: {acc:.4f} | alternative: "
              f"{summary['alternative_accuracy']:.4f}")
    removed = metadata["data"]["train_images_removed_for_test_overlap"]
    print("\nIndependence note:")
    if metadata["data"]["keep_overlap"]:
        print("  !! Training was run with --keep-overlap: Test images were in the training "
              "data, so these numbers are NOT trustworthy.")
    else:
        print(f"  {removed} train images that matched Test images were removed before "
              "training. Duplicate checks are heuristic (they can miss crops/rotations),\n"
              "  so Test performance may still be somewhat optimistic.")
    print("\nSaved: outputs/evaluation_report.csv, outputs/charts/confusion_matrix.png, "
          "outputs/predictions/test_predictions.csv")
    return summary
