# Dataset — Loan Prediction (Dream Housing Finance practice dataset)

## Source

This project uses the well-known **"Loan Prediction"** practice dataset, originally hosted
as the *Loan Prediction Problem III* practice competition on Analytics Vidhya
(https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/) and
widely mirrored as a public, freely-downloadable CSV (it is also distributed under this name
on Kaggle). It is a standard teaching/practice dataset with no restricted-access license —
there is no paywall, login, or usage fee to obtain it.

The exact copy used in this project was downloaded from a public GitHub mirror:

```
https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv
```

## Where to place it

Save the file as:

```
data/raw/loan_prediction.csv
```

You can download it yourself with:

```bash
mkdir -p data/raw
curl -L -o data/raw/loan_prediction.csv \
  https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv
```

(This exact file is already included at `data/raw/loan_prediction.csv` in this delivered
project, so this step is only needed if you are re-cloning the code without the data, or
want to confirm you have the same file.)

## Shape and schema

- **614 rows, 13 columns** as downloaded.
- **Target column:** `Loan_Status` — `Y` (loan approved) / `N` (loan not approved). The code
  converts this to a binary integer target (`1` = Eligible, `0` = Not Eligible) and treats
  it as the thing being predicted.
- **Identifier column (dropped, never used as a feature):** `Loan_ID`.
- **Feature columns (11, used as model inputs):**

| Column | Meaning |
|---|---|
| `Gender` | Male / Female |
| `Married` | Applicant married (Y/N) |
| `Dependents` | Number of dependents (0, 1, 2, 3+) |
| `Education` | Graduate / Not Graduate |
| `Self_Employed` | Self-employed (Y/N) |
| `ApplicantIncome` | Applicant's monthly income |
| `CoapplicantIncome` | Co-applicant's monthly income |
| `LoanAmount` | Requested loan amount, in thousands |
| `Loan_Amount_Term` | Loan repayment term, in months |
| `Credit_History` | Whether credit history meets guidelines (1/0) |
| `Property_Area` | Urban / Semiurban / Rural |

## Data quality notes (measured on the actual file)

- **No duplicate rows** were found.
- **No rows with a missing/invalid target** were found (all 614 rows have a valid `Y`/`N`).
- **Missing values per column** (raw data, before imputation):

  | Column | Missing count |
  |---|---|
  | Credit_History | 50 |
  | Self_Employed | 32 |
  | LoanAmount | 22 |
  | Dependents | 15 |
  | Loan_Amount_Term | 14 |
  | Gender | 13 |
  | Married | 3 |

  All other columns have zero missing values. These are handled by the imputers inside the
  shared preprocessing pipeline (median for numeric, most-frequent for categorical) — see
  `src/data_preprocessing.py`.

- **Class distribution (cleaned target):** ~68.7% Eligible / ~31.3% Not Eligible — a
  moderate imbalance, which is why F1-score (not raw accuracy) is used to rank models.

## No target leakage

`Loan_ID` is dropped (pure identifier, no predictive meaning). There are no post-decision
fields in this dataset (e.g. no disbursal date, no final EMI/repayment record) that could
leak the outcome — every remaining column describes information available **before** a
lending decision would be made, which is what makes this a legitimate pre-decision
prediction problem.

## Scope & Multi-Product Relationship

The authentic dataset contains applications specifically for residential/home loans. The web application includes options and official document checklists for 5 other loan products (Personal, Vehicle, Education, Agricultural, MSME) to demonstrate retail banking system design, regulatory compliance checklists, and cash-flow affordability rules. However, the underlying machine learning model is strictly trained on this 614-record housing loan dataset and has not been trained on separate multi-product empirical loan portfolios. Synthetic labels are explicitly not used in this project to preserve methodological honesty.

## License / usage notes

This is a widely-used public practice/teaching dataset with anonymised, non-identifying
applicant records. It is used here strictly for an educational course project. No real bank
or real applicants are represented, and no output of this project should be interpreted as
an actual lending decision.
