# Handwritten Digit Recognition Using Machine Learning
### A Comparative Study of Classification Algorithms

Author: Ayush Kumar · Roll No. 24BEECA11 · ECE (Avionics), Central University of Jammu

Compares six classical classifiers (Logistic Regression, SVM-RBF, KNN, Decision Tree, Random Forest,
Gaussian Naive Bayes) on the scikit-learn handwritten digits dataset (1,797 samples, 8×8 images,
64 features, 10 classes), with a Streamlit app for drawing and predicting digits.
Reference paper: *Comparison of Classical Machine Learning Algorithms in the Task of Handwritten Digits Classification* (2021).

## Installation
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python main.py                 # load, preprocess, train, evaluate, plot, save models + results
streamlit run app.py           # launch the drawing interface (http://localhost:8501)
python tests_ui_strokes.py     # optional: pipeline sanity check with synthetic strokes
```
`main.py` must be run once before `app.py` (it creates `models/`).

## Structure
| Path | Purpose |
|---|---|
| `main.py` | End-to-end experiment pipeline |
| `app.py` | Streamlit drawing UI (model selector, prediction, probabilities) |
| `src/preprocessing.py` | Loading, inspection, 80:20 stratified split, StandardScaler (fit on train only) |
| `src/training.py` | Model definitions and timed training |
| `src/evaluation.py` | Metrics, confusion matrices, all plots |
| `src/prediction.py` | Canvas → 64-feature conversion and prediction |
| `models/` | Saved models (`best_model.joblib`, per-model files, `scaler.joblib`) |
| `outputs/` | `results.csv`, confusion matrices, classification reports, figures |
| `dataset/` | CSV copy of the dataset |
| `report/` | Project report (DOCX + PDF) |

## Notes
* Random seed 42; stratified split; scaler fitted on the training set only (no leakage).
* Canvas drawings are converted with the same procedure used to build the dataset
  (32×32 bitmap → 4×4 block counts, range 0–16). Hand-drawn input differs from the dataset's
  writers, so accuracy on drawn digits is lower than test-set accuracy. Use a pen width of about 18.
* scikit-learn ≥1.9 prints a FutureWarning for `SVC(probability=True)`; it is harmless
  (feature removed in 1.11, so keep `scikit-learn<1.11` or switch to `CalibratedClassifierCV`).
* Metrics are macro-averaged. Timings depend on the machine.
