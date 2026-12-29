"""Single source of truth for paths, image settings, and training constants.

Every other module imports from here so that training, evaluation, and the
Streamlit app can never disagree about image size, class folders, or file names.
"""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "datasets"
TRAIN_DIR = DATASET_DIR / "train"       # exact folder names from the dataset
TEST_DIR = DATASET_DIR / "Test"         # (capital T: matters on Linux / Colab)
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
CACHE_DIR = OUTPUTS_DIR / "cache"

# ---- Saved artifacts -------------------------------------------------------
SCALER_PATH = MODELS_DIR / "scaler.joblib"
PCA_PATH = MODELS_DIR / "pca_model.joblib"
SVM_PATH = MODELS_DIR / "svm_model.joblib"
BASELINE_SVM_PATH = MODELS_DIR / "svm_no_pca_baseline.joblib"
BASELINE_PCA_PATH = MODELS_DIR / "baseline_pca_model.joblib"
REFERENCE_PATH = MODELS_DIR / "reference_stats.joblib"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_CSV_PATH = OUTPUTS_DIR / "evaluation_report.csv"

# ---- Images ----------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_SIZE = (224, 224)   # MobileNetV2 default input size (width, height)
MAX_UPLOAD_MB = 10
MIN_IMAGE_SIDE = 32       # smaller images are rejected as unusable

# ---- Training --------------------------------------------------------------
SEED = 42
VALIDATION_FRACTION = 0.20
NEAR_DUPLICATE_MAX_DISTANCE = 4   # dHash distance (out of 64 bits)
FEATURE_BATCH_SIZE = 32

# Hyper-parameter search space (all tuned on the validation subset only)
PCA_VARIANCE_CANDIDATES = [0.90, 0.95, 0.99]
SVM_C_CANDIDATES = [0.1, 1, 10, 100]
SVM_GAMMA_CANDIDATES = ["scale", 0.001, 0.0001]
SVM_KERNELS = ["rbf", "linear"]

# ---- Inference warnings ----------------------------------------------------
LOW_CONFIDENCE_THRESHOLD = 0.60   # max class probability below this -> warning
OOD_PERCENTILE = 99               # validation nearest-neighbour distance percentile

MODEL_VERSION = "fish-screening-svm-1.2"
