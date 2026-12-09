# AI-Driven Clinical Decision Support System: Heart Disease Risk Flagging

Code for the Module 2215 (Artificial Intelligence and Machine Learning) assignment. The prototype CDSS flags patients at high risk of heart disease so that clinicians can prioritise them for review. It compares Gaussian Naive Bayes, K-Nearest Neighbours, a Support Vector Machine and a PyTorch multilayer perceptron, explains predictions with SHAP, and stress-tests the system for noise, missing data, low prevalence and an unseen hospital.

## Dataset
**UCI Heart Disease** (Janosi, Steinbrunn, Pfisterer and Detrano, 1988), https://doi.org/10.24432/C52P4X, licence CC BY 4.0.
The four "processed" files (Cleveland, Hungarian, Switzerland, VA Long Beach; 920 patients, 13 features) are in `data/raw/`. If they are missing, the notebook downloads them automatically from the UCI repository on its first run. To download them by hand:

```bash
for s in cleveland hungarian switzerland va; do
  curl -L -o data/raw/processed.$s.data \
    https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.$s.data
done
```

## How to run
Requires Python 3.10 or newer. A GPU is not needed; the whole notebook runs on a laptop CPU in about 4 minutes.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/CDSS_Heart_Disease.ipynb   # then: Run All
```

Or run it headless:

```bash
cd notebooks
python -c "import nbformat; from nbclient import NotebookClient as C; nb=nbformat.read('CDSS_Heart_Disease.ipynb',4); C(nb,timeout=3600).execute(); nbformat.write(nb,'CDSS_Heart_Disease.ipynb')"
```

All random seeds are fixed (`SEED = 42`), so a re-run reproduces the reported results.

## Project structure
| Path | Contents |
|---|---|
| `data/raw/` | The four UCI Heart Disease files (downloaded automatically if absent) |
| `src/cdss.py` | Data loading and cleaning, leakage-safe preprocessing, scikit-learn-compatible PyTorch MLP, clinical metrics |
| `src/architecture_drawio.py` | Generates the editable system-architecture diagram `figures/architecture.drawio` (Figure 1) |
| `notebooks/CDSS_Heart_Disease.ipynb` | Full pipeline: EDA → tuning → evaluation → robustness → SHAP → CDSS report |
| `figures/` | Every figure used in the report (PNG), the draw.io source of Figure 1, and screenshots of the notebook run (`figures/screenshots/`) |
| `results/` | Every results table (CSV) and the saved model (`cdss_model.joblib`) |

## Pipeline summary
1. **Cleaning:** `?` read as missing; cholesterol = 0 and blood pressure = 0 recoded as missing; target = `num > 0`; `ca` dropped (66% missing).
2. **Split:** stratified 80/20 hold-out on target × hospital.
3. **Pipeline** (`imblearn`): median/mode imputation → standardisation → one-hot encoding → optional SMOTE → classifier. The pipeline is refitted inside every CV fold, so nothing leaks from validation or test data.
4. **Tuning:** `GridSearchCV`, 5-fold stratified, ROC-AUC. The MLP uses early stopping on an internal validation split.
5. **Operating threshold:** chosen from out-of-fold training predictions to give sensitivity ≥ 0.90.
6. **Evaluation:** accuracy, PPV, sensitivity, specificity, NPV, F1, ROC-AUC, PR-AUC, Brier score, bootstrap 95% CIs.
7. **Robustness:** Gaussian noise, random missing values, 10% prevalence simulation, leave-one-hospital-out external validation, missing-indicator ablation.
8. **Explainability:** KernelSHAP on the best model (global importance and per-patient waterfall plots) and an example clinician-facing report.
