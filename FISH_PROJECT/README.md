# Automated Fish Disease Identification Through Image Processing and Machine Learning

An image-based **preliminary screening** project. It is **not** a confirmed veterinary
diagnostic system: visual symptoms of different fish diseases overlap, and every result must
be verified by a qualified fish-health professional. No treatment advice is given.

## 1. Overview
Fish image -> preprocessing -> EfficientNetB0 features -> StandardScaler -> selected PCA/SVM -> predicted class.

Classes (taken from the `train/` folder names): Bacterial diseases - Aeromoniasis,
Bacterial gill disease, Bacterial Red disease, Fungal diseases Saprolegniasis,
Healthy Fish, Parasitic diseases, Viral diseases White tail disease.

EfficientNetB0 is pretrained on ImageNet and used only as a **fixed feature extractor**. It was
not trained to diagnose fish diseases. The scaler and SVM learn from your fish images. PCA is
selected only when it improves validation macro-F1.

## 2. Technologies
| Tool | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow/Keras (EfficientNetB0, optional MobileNetV2) | Turns an image into 1280 numbers (CNN features) |
| Pillow + OpenCV | Decode images (Pillow, RGB, EXIF-rotation) and resize (OpenCV) |
| scikit-learn | StandardScaler, PCA, SVM, metrics, stratified group split |
| Matplotlib | Charts (class distribution, tuning, confusion matrix) |
| Streamlit | Web app |
| ReportLab | PDF report |
| Joblib + JSON | Saved models, class names, metadata |

Images are resized to 224x224. Preprocessing follows the selected backbone's ImageNet input
convention: MobileNetV2 uses [-1, 1], while EfficientNetB0 uses its built-in input rescaling.
`src/preprocessing.py` is used by training, evaluation and the app.

## 3. Folder structure
```
FISH_PROJECT/
├── datasets/
│   ├── train/<class>/       training images (never modified by the code)
│   ├── Test/<class>/        held-out test images (never modified by the code)
│   └── roboflow_source/     preserved original export; not loaded by the code
├── src/                     all logic (config.py holds shared settings)
├── app/                     Streamlit app
├── models/                  created by training
├── outputs/                 charts, reports, predictions, evaluation_report.csv
├── tests/  documentation/
├── main.py  requirements.txt  pytest.ini  README.md  .gitignore
```
Changes from the requested layout: added `src/config.py` (one place for paths and settings),
`app/__init__.py` and `pytest.ini` (so imports work), and extra files in `models/`
(`reference_stats.joblib`, `svm_no_pca_baseline.joblib`).

## 4. Install (Windows PowerShell, VS Code terminal)
```powershell
cd path\to\FISH_PROJECT
py -3.11 -m venv .venv
# if activation is blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Use Python 3.10 to 3.12. The first training run downloads the EfficientNetB0 ImageNet weights, so
internet is needed once. The supplied data is expected in `datasets/train/` and
`datasets/Test/`, with one class folder per label in each split. Keep the capitalization of
`Test` on Linux and Colab.

## 5. Run the project
```powershell
python main.py inspect      # counts, corrupted files, duplicates, train/Test overlap
python main.py train        # EfficientNetB0 features -> validation-selected PCA/SVM, saves models/
python main.py evaluate     # final test-set evaluation
python main.py predict --image "path\to\fish.jpg"
streamlit run app/app.py    # web app (or: python main.py app)
python -m pytest            # tests
```
Extracted features are cached in `outputs/cache/` so re-training is fast.
Delete that folder if you change images.

## 6. How the data is handled
* `train/` is split into train and validation subsets (stratified by class). Copies of the same
  picture (for example the same image saved as .jpg and .png) are kept on the **same side** of the
  split so validation is not inflated.
* Scaler, PCA and SVM are fitted on the training subset only.
* PCA variance (0.90 / 0.95 / 0.99), SVM kernel, C and gamma are chosen by **validation macro-F1**.
* `Test/` is used once, by `evaluate`. Its labels are never used for training or tuning.
* **Test overlap:** `python main.py inspect` checks whether Test images also exist in train. If
  they do, `train` removes those train images first (comparing images only, never labels) so the
  Test set stays a fair final exam. Use `--keep-overlap` only to see how misleading overlap is.
* A comparison model without PCA is also tuned and reported.
* Hyperparameters are selected on the grouped validation split. After selection, the saved
  scaler, PCA, and classifiers are refit using all eligible training images, including the
  validation images. The validation score in metadata is from before this refit.

## 7. Understanding the metrics
* **Accuracy**: share of images classified correctly.
* **Precision** (per class): of the images predicted as this class, how many really are.
* **Recall** (per class): of the real images of this class, how many were found.
* **F1**: balance of precision and recall. **Macro** averages classes equally.
* **Confusion matrix**: rows = true class, columns = predicted class; off-diagonal cells show
  which diseases get confused.
Always read the per-class numbers; a good average can hide a weak class.

## 8. The app
Upload a JPG/JPEG/PNG/WEBP → preview → validation → prediction with class scores → warnings →
optional heat-map → downloadable PDF. The app only loads saved models; if they are missing it tells
you to run training first.
* The predicted class comes from the SVM decision function. The displayed score is the selected
  class's SVM **probability estimate** (Platt scaling); it can differ from the highest probability
  because probability calibration and the SVM decision can rank classes differently. It is not
  diagnostic certainty.
* Warnings appear for low confidence and for images far from the training images. These are
  heuristics and cannot guarantee detection of unknown diseases or non-fish images.
* The heat-map comes from a linear surrogate of the SVM classifier (the SVM has no gradients,
  so classic Grad-CAM is not possible). It is not proof of disease and can highlight background.

## 9. Google Colab
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/FISH_PROJECT
!pip install -q opencv-python-headless reportlab streamlit scikit-learn matplotlib
!python main.py inspect
!python main.py train
!python main.py evaluate
```
Colab runs Linux, where folder names are case-sensitive (`train` vs `Test` must match exactly).
Place both split folders inside `datasets/` before running the commands.
Run the Streamlit app locally in VS Code rather than in Colab.

## 10. Known limitations
* Small dataset; many images are format copies or near-copies, so the number of truly different
  images is lower than the file count.
* The dataset now has seven classes. The Roboflow FishDiseaseDetection export (CC BY 4.0) is
  preserved under `datasets/roboflow_source/`; its training and validation images were added to
  `train/`, and its test images were added to `Test/`. The latest EfficientNetB0 run removed
  1,083 identical or near-identical training images based on image comparison, then reached
  96.3% accuracy and 95.0% macro-F1 on the combined 670-image Test set. This combines 500
  images from the original dataset and 170 from the Roboflow export. These are dataset-specific
  results, not evidence of field accuracy; duplicate detection is heuristic, and the new classes
  have only 23 and 26 test images respectively.
* Dataset images may differ from real pond/tank photos (lighting, background, species).
* Duplicate detection is heuristic and can miss crops or rotations.
* Test accuracy can still be optimistic if the dataset's images come from the same sources.
* Different diseases can look alike; labels may contain errors.

## 11. Future improvements
Collect independent field photos for testing; fine-tune the CNN; try other backbones
(for example EfficientNet); data augmentation; probability calibration on more data;
object detection to crop the fish; expert-verified labels.


