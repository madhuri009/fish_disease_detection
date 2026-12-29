"""Command-line entry point.

    python main.py inspect                 # dataset counts, corrupted files, duplicates
    python main.py train                   # extract features, fit PCA + SVM, save models
    python main.py evaluate                # final test-set evaluation
    python main.py predict --image x.jpg   # classify one image
    python main.py app                     # launch the Streamlit app
"""
import argparse
import json
import subprocess
import sys

from src import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Fish disease identification project")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="Inspect dataset")
    train = sub.add_parser("train", help="Train the PCA + SVM pipeline")
    train.add_argument("--keep-overlap", action="store_true",
                       help="Do NOT remove train images that duplicate Test images (not recommended)")
    train.add_argument("--backbone", choices=["MobileNetV2", "EfficientNetB0"],
                       default="EfficientNetB0", help="ImageNet feature extractor")
    sub.add_parser("evaluate", help="Evaluate on the Test folder")
    pred = sub.add_parser("predict", help="Predict one image")
    pred.add_argument("--image", required=True)
    sub.add_parser("app", help="Launch Streamlit app")
    args = parser.parse_args()

    if args.command == "inspect":
        from src.dataset_loader import inspect_dataset
        inspect_dataset()
    elif args.command == "train":
        from src.train_model import run_training
        run_training(keep_overlap=args.keep_overlap, backbone=args.backbone)
    elif args.command == "evaluate":
        from src.evaluate_model import run_evaluation
        run_evaluation()
    elif args.command == "predict":
        from src.predict import FishDiseasePredictor
        result = FishDiseasePredictor().predict_path(args.image)
        config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = config.PREDICTIONS_DIR / "last_prediction.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        print("\nPreliminary screening only; verify with a fish-health professional.")
    elif args.command == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(config.ROOT_DIR / "app" / "app.py")])


if __name__ == "__main__":
    main()
