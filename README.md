# A Machine Learning-Based Loan Approval Prediction System for Smart Banking Applications

> **Educational ML prediction only — not a real banking approval decision.**

A complete, reproducible final-year project: a Flask web app backed by a scikit-learn
classification pipeline trained on a public loan-approval dataset, built for a Review-2
presentation.

---

## 1. Project overview and objective

Manual loan-eligibility screening is slow and inconsistent. This project builds a
**decision-support** system that takes an applicant's basic profile (income, credit
history, dependents, etc.) and predicts whether they would likely be **Eligible** or
**Not Eligible** for a loan, based on patterns learned from a historical, public practice
dataset. The objective is to demonstrate a full, honest ML workflow — data cleaning,
leakage-safe preprocessing, multi-model comparison, metric-driven model selection, and a
working web interface — **not** to build a production banking system.

## 2. Problem statement

Given an applicant's demographic and financial details (gender, marital status,
dependents, education, employment type, income, requested loan amount, term, credit
history, and property area), predict the binary outcome `Loan_Status` (Eligible / Not
Eligible), using only information that would realistically be available **before** a
lending decision is made.

## 3. Features

- Clean, leakage-safe preprocessing pipeline (`ColumnTransformer` + `Pipeline`), fit only on
  training data and reused unchanged at inference time.
- Five required candidate models trained and fairly compared: Logistic Regression, Decision
  Tree, Random Forest, KNN, Gradient Boosting.
- Stratified 5-fold cross-validation on the training split, plus a final held-out test-set
  evaluation with accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and
  classification report — all **real, measured** numbers (see Section 10).
- Saved EDA figures with interpretation, saved model-comparison chart, saved confusion
  matrices.
- A simple, polished Bootstrap-based Flask web app with input validation, dropdowns, and two
  fictional demo scenarios — no paid services or API keys required.
- Modular, typed, logged code; a manual testing checklist; a Review-2 presentation outline.

## 4. Dataset source and setup

See [`data/README.md`](data/README.md) for full details. In short: this is the public
**Loan Prediction** practice dataset (614 rows, 13 columns), originally from the Analytics
Vidhya "Loan Prediction Problem III" practice competition, downloaded from a public GitHub
mirror. It is already included at `data/raw/loan_prediction.csv` in this project. To
re-download it yourself:

```bash
mkdir -p data/raw
curl -L -o data/raw/loan_prediction.csv \
  https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv
```

## 5. Architecture / workflow

```mermaid
flowchart TD
    A[Raw CSV: data/raw/loan_prediction.csv] --> B[src/data_preprocessing.py\nload + clean + build ColumnTransformer]
    B --> C[src/train.py\n80:20 stratified split]
    C --> D[Train 5 candidate model pipelines\nLogReg / DecisionTree / RandomForest / KNN / GradientBoosting]
    D --> E[5-fold stratified CV on train split]
    D --> F[Evaluate once on held-out test split]
    F --> G[reports/model_comparison.csv\n+ figures + confusion matrices]
    F --> H{Best F1-score?}
    H --> I[models/best_model_pipeline.joblib\n+ best_model_metadata.json]
    I --> J[src/predict.py\nload pipeline once]
    J --> K[app.py Flask web app]
    K --> L[templates/index.html\napplicant form]
    L --> M[POST /predict]
    M --> J
    J --> N[templates/result.html\nEligible / Not Eligible + confidence]
```

Text version, if Mermaid isn't rendered:

```
raw CSV -> clean + preprocess -> 80:20 split -> train 5 model pipelines
   -> 5-fold CV (train split) + test-set evaluation -> model_comparison.csv + figures
   -> pick best by F1 -> save pipeline (joblib) -> Flask app loads it once
   -> form submission -> predict.py -> result page (Eligible/Not Eligible + confidence)
```

## 6. Installation instructions

Requires Python 3.11+.

```bash
git clone <this-repo-or-copy-this-folder>
cd loan-approval-prediction
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 7. Commands to run EDA, training, evaluation, and Flask

```bash
# 1. (Optional) inspect the raw + cleaned data from the command line
python -m src.data_preprocessing

# 2. Train all 5 models, run EDA, save figures/reports/best model (takes a few seconds)
python -m src.train

# 3. Re-evaluate the already-saved best pipeline (no retraining)
python -m src.evaluate

# 4. Run the Flask web app
python app.py
# then open http://127.0.0.1:5000 in a browser
```

(The `notebooks/01_eda_and_modeling.ipynb` notebook mirrors this same code with the actual
captured outputs, for readers who prefer a notebook walkthrough — `pip install notebook`
first if you want to re-open/re-run it.)

## 8. Preprocessing pipeline explained

Implemented in `src/data_preprocessing.py::build_preprocessor()` as a single
`ColumnTransformer` wrapped in a `Pipeline` with each estimator:

- **Numeric columns** (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`,
  `Loan_Amount_Term`, `Credit_History`): median imputation (robust to the right-skewed
  income/loan-amount distributions) → `StandardScaler` (needed by Logistic Regression and
  KNN, which are sensitive to feature magnitude).
- **Categorical columns** (`Gender`, `Married`, `Dependents`, `Education`,
  `Self_Employed`, `Property_Area`): most-frequent imputation → `OneHotEncoder` with
  `handle_unknown="ignore"` so an unexpected category at inference time is safely ignored
  instead of crashing the app.
- The whole transformer is **fit only on the training split** inside each model's
  `Pipeline.fit()` call — test data and the Flask app's live input never influence the
  imputer/scaler/encoder statistics, which is what prevents data leakage.
- Because preprocessing lives *inside* the same pipeline object that gets saved to
  `models/best_model_pipeline.joblib`, the Flask app applies the **exact same**
  transformation used during training — there is no risk of training/serving skew.

## 9. Models compared

| # | Model | Library |
|---|---|---|
| 1 | Logistic Regression | `sklearn.linear_model.LogisticRegression` |
| 2 | Decision Tree Classifier | `sklearn.tree.DecisionTreeClassifier` |
| 3 | Random Forest Classifier | `sklearn.ensemble.RandomForestClassifier` |
| 4 | K-Nearest Neighbors Classifier | `sklearn.neighbors.KNeighborsClassifier` |
| 5 | Gradient Boosting Classifier | `sklearn.ensemble.GradientBoostingClassifier` |

### Why no TensorFlow/Keras neural network

The brief allows an optional NN "only if the dataset is sufficiently large and the
neural-network comparison is justified." This dataset has **614 rows and 11 input
features** — far too small for a neural network to have any realistic advantage over the
classical models above; it would mostly add variance and overfitting risk without a
meaningful accuracy gain. It is therefore **excluded** rather than forced in. `config.py`
has an `INCLUDE_NEURAL_NETWORK` flag documenting this decision for anyone who wants to
extend the project later on a larger dataset.

## 10. Evaluation methodology and actual results

- **Prediction Scope & Dataset Transparency:** The machine learning model is trained and evaluated strictly on the authentic Analytics Vidhya / Kaggle Loan Prediction dataset (614 rows, 11 features), representing historical housing/home loan applications. Other loan products available in the application (Personal, Vehicle, Education, Agricultural, MSME) provide domain document checklists and debt-to-income policy guidance; no synthetic labels or artificial multi-loan training records are used.
- **Leakage-Free Data Split:** 80:20 train/test split, `random_state=42`, stratified by `Loan_Status`. (Train = 491 rows, Test = 123 rows.) The test split is held out completely during hyperparameter tuning, model selection, and threshold decisions.
- **Model Selection & Tuning Protocol:** Hyperparameters are tuned via 5-fold Stratified Cross-Validation on the *training split only* (`X_train`), scored by F1 with a minority class-0 recall gate ($\ge 0.25$) to reject degenerate majority-predicting models. Decision threshold (Youden's J statistic) is determined from training set out-of-fold cross-validation predictions.
- **Held-Out Test Set Evaluation:** The finalized pipeline is evaluated exactly once on the untouched held-out test split ($N=123$).

**Actual, measured results from the reproducible run (`python -m src.train`):**
(Also saved to `reports/model_comparison.csv` and `models/best_model_metadata.json`):

| Model | CV F1 (Train) | CV F1 Std | CV Recall (Class 0) | Test Accuracy | Balanced Acc | Precision | Recall (Eligible) | Recall (Class 0) | Test F1 | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **KNN** | **0.8676** | ±0.0261 | 0.3896 | **0.8537** (105/123) | **0.7777** | 0.8384 | 0.9765 | 0.5789 | **0.9022** | 0.8059 | 0.8477 |
| GradientBoosting | 0.8663 | ±0.0272 | 0.4416 | 0.8537 (105/123) | 0.7850 | 0.8454 | 0.9647 | 0.6053 | 0.9011 | 0.8099 | 0.8687 |
| RandomForest | 0.8644 | ±0.0293 | 0.4481 | 0.8862 (109/123) | 0.8303 | 0.8737 | 0.9765 | 0.6842 | 0.9222 | 0.8551 | 0.8690 |
| LogisticRegression | 0.8636 | ±0.0235 | 0.4091 | 0.8618 (106/123) | 0.7836 | 0.8400 | 0.9882 | 0.5789 | 0.9081 | 0.8147 | 0.8690 |
| DecisionTree | 0.8612 | ±0.0294 | 0.4481 | 0.8537 (105/123) | 0.7850 | 0.8454 | 0.9647 | 0.6053 | 0.9011 | 0.8099 | 0.8260 |

**Confusion Matrix on Held-Out Test Set (KNN):**
- True Negatives (TN): 22
- False Positives (FP): 16
- False Negatives (FN): 2
- True Positives (TP): 83

**Small Dataset Statistical Limitations:**
With a total dataset of 614 rows and a held-out test split of 123 rows, each single classification outcome represents $\approx 0.813\%$ of test accuracy. The difference across models on the test set is just 1 to 4 samples (105 to 109 correct predictions out of 123). Therefore, 5-fold cross-validation performance across training folds (`cv_f1_mean = 0.8676`) is the primary variance-reduced indicator of statistical generalization.

## 11. How the best model was selected

**Selection criterion: Highest 5-fold CV F1 score on training data with class-0 recall $\ge 0.25$ gate.**
The target distribution is imbalanced (~68.6% Eligible / ~31.4% Not Eligible in train), so F1-score balances precision and recall on the positive class while the recall gate ensures non-eligible applicants are not ignored. Model selection and threshold derivation (`threshold = 0.7273` via Youden's J on out-of-fold probabilities) were frozen *before* evaluating on the held-out test set.

**Result: KNN** is the winning model on training cross-validation (CV F1 = 0.8676 ± 0.0261, Test F1 = 0.9022, Test Accuracy = 85.37%, ROC-AUC = 0.8477). Its fitted pipeline is saved at `models/best_model_pipeline.joblib`, alongside `models/best_model_metadata.json` documenting the full selection protocol, hyperparameter configuration (`n_neighbors=11, metric='euclidean', weights='uniform'`), and test metrics.

## 12. How to use the web application

1. Run `python -m src.train` once (already done for this delivered copy — the model file is
   included).
2. Run `python app.py` and open `http://127.0.0.1:5000`.
3. Either click one of the four labelled **fictional profile** buttons (2 Strong Profiles, 2 Weak Profiles) to auto-fill the form,
   or fill in the applicant fields yourself (dropdowns for categorical fields, numeric
   inputs with sensible constraints for income/loan amount/term).
4. Click **Predict Loan Eligibility**. The result page shows the predicted class
   (Eligible / Not Eligible), the model's confidence (P(Eligible) from the trained
   pipeline's `predict_proba`), and a repeated disclaimer that this is not a real bank
   decision.
5. Invalid input (e.g. negative income, an out-of-range value, or a missing field) is caught
   by server-side validation in `src/predict.py::validate_and_coerce_input` and shown back
   to you as a clear error message on the same form — the app never crashes on bad input.

## 13. Screenshots

Screenshot placeholders for the presentation deck — capture these once the app is running
locally and drop the PNGs into `reports/figures/` (or a `reports/screenshots/` folder):

- `screenshot_home_form.png` — the home page with the empty applicant form.
- `screenshot_demo_filled.png` — the form auto-filled via a fictional demo button.
- `screenshot_result_eligible.png` — the result page for an "Eligible" prediction.
- `screenshot_result_not_eligible.png` — the result page for a "Not Eligible" prediction.
- `screenshot_invalid_input.png` — the form showing a validation error.

## 14. Limitations and ethical considerations

- **Biased historical data → biased predictions.** This dataset reflects historical lending
  patterns, which may themselves encode social or economic bias (e.g. around income,
  employment type, or geography). A model trained on it can reproduce or amplify that bias;
  it should never be treated as a neutral, "objective" ground truth.
- **Educational only.** This project is a course exercise using a small public practice
  dataset (614 rows). It has not been validated for, and must not be used for, real lending
  decisions.
- **No unreviewed automated lending decisions.** Any real-world use of a system like this
  would require human review, regulatory compliance (e.g. fair-lending law), documented
  model governance, and ongoing bias/drift monitoring — none of which this demo provides.
- **Data privacy and fairness require attention.** Even though this dataset is public and
  anonymised, a production system would need to handle applicant data under proper privacy
  law, and would need fairness audits across protected attributes (e.g. gender) before any
  deployment.
- **Small dataset.** 614 rows and a single historical snapshot is not enough to guarantee the
  model generalises to a different population, time period, or lending market.

## 15. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError` for `data/raw/loan_prediction.csv` | Run the download command in Section 4 / `data/README.md`, or confirm the included CSV wasn't moved/deleted. |
| `ModelNotFoundError` when starting the Flask app | Run `python -m src.train` first — the app loads a pre-trained pipeline, it never trains on startup. |
| `ModuleNotFoundError: No module named 'src'` | Always run commands from the project root (`loan-approval-prediction/`), using `python -m src.train` (not `python src/train.py`). |
| Form submission shows a validation error | Check the message — it names the exact field and constraint that failed (e.g. "Loan Amount Requested must be a positive number"). |
| Port 5000 already in use | Run `flask run --port 5001` or edit the `port=` argument in `app.py`'s `app.run(...)` call. |
| Different metrics after re-running `python -m src.train` | Shouldn't happen — `random_state=42` is fixed for the split and every randomised estimator. If you see different numbers, check you're using the same `data/raw/loan_prediction.csv` and library versions in `requirements.txt`. |
| Want to change the SECRET_KEY | Set the `SECRET_KEY` environment variable before running the app; a safe development fallback is used otherwise (see `src/config.py`). |

## Manual testing checklist

- [x] `python -m src.data_preprocessing` runs and prints the correct raw/cleaned shapes.
- [x] `python -m src.train` runs end-to-end, saves `reports/model_comparison.csv`, 14 figure
      files, `models/best_model_pipeline.joblib`, and `models/best_model_metadata.json`.
- [x] `python -m src.evaluate` re-loads the saved pipeline and reproduces the same test
      metrics without retraining.
- [x] `python -m src.predict` runs the two fictional demo scenarios end-to-end.
- [x] Flask home page (`GET /`) returns HTTP 200 and renders the form.
- [x] A valid form submission (`POST /predict`) returns HTTP 200 with an Eligible/Not
      Eligible result.
- [x] An invalid submission (e.g. non-numeric income) returns HTTP 400 with a clear error,
      not a stack trace.
- [x] An unrecognised category value is rejected by validation before it reaches the model.
- [x] An unknown URL (`GET /does-not-exist`) returns HTTP 404.

(These were all executed against this exact codebase — see Section 3 of the final chat
summary for a statement of what was actually run vs. generated.)

## Project structure

```text
loan-approval-prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── README.md
│   └── raw/loan_prediction.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   ├── best_model_pipeline.joblib
│   └── best_model_metadata.json
├── reports/
│   ├── figures/            (14 PNGs — EDA + comparison + confusion matrices)
│   ├── metrics/classification_reports.txt
│   ├── model_comparison.csv
│   └── review2_presentation_outline.md
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
└── static/
    ├── css/style.css
    └── js/main.js
```
