# Review-2 Presentation Outline
## A Machine Learning-Based Loan Approval Prediction System for Smart Banking Applications

10–12 slide outline, a 2-minute demo script, and 15 likely viva questions with short,
accurate answers, all based on the real, measured results in this project (see
`reports/model_comparison.csv` and the main `README.md`).

---

## Slide-by-slide outline

### Slide 1 — Title
- **Project title:** A Machine Learning-Based Loan Approval Prediction System for Smart
  Banking Applications
- Team name / roll numbers / guide name — *[placeholder: fill in your team details]*
- Institution and department — *[placeholder]*
- Review-2, date — *[placeholder]*

### Slide 2 — Problem Statement
- Manual loan-eligibility screening is slow, inconsistent, and hard to scale.
- Goal: predict `Loan_Status` (Eligible / Not Eligible) from applicant details, as a
  **decision-support** aid — not an automated bank decision.
- Insert: none (text only).

### Slide 3 — Objective
- Build a leakage-safe, reproducible ML pipeline comparing 5 classical models.
- Select the best model using a clearly justified metric (F1-score).
- Ship it behind a simple Flask web form for a live demo.
- Insert: none (text only).

### Slide 4 — Dataset
- Public "Loan Prediction" practice dataset (Analytics Vidhya / widely mirrored), 614 rows,
  13 columns, binary target `Loan_Status`.
- Feature summary table (income, credit history, dependents, etc.).
- Insert: `reports/figures/01_target_distribution.png`

### Slide 5 — System Workflow
- Raw CSV → clean/preprocess → train/test split → train 5 pipelines → evaluate → pick best
  → save pipeline → Flask app loads it → user submits form → prediction shown.
- Insert: the Mermaid/ASCII diagram from `README.md` Section 5 (screenshot or redraw it).

### Slide 6 — Preprocessing
- Median imputation + scaling for numeric columns; most-frequent imputation + one-hot
  encoding (`handle_unknown="ignore"`) for categorical columns.
- Built as one `ColumnTransformer` inside a `Pipeline`, fit only on training data —
  prevents leakage and guarantees train/serve consistency.
- Insert: `reports/figures/02_missing_values.png`

### Slide 7 — EDA Findings
- ~69% Eligible / 31% Not Eligible → moderate class imbalance.
- `Credit_History` is visually the strongest single predictor of approval.
- Income and loan amount are right-skewed with some high-value outliers.
- Insert: `reports/figures/04_categorical_vs_target.png` and
  `reports/figures/05_correlation_heatmap.png`

### Slide 8 — Algorithms Compared
- Logistic Regression, Decision Tree, Random Forest, KNN, Gradient Boosting.
- Each wrapped in the same preprocessing pipeline for a fair, apples-to-apples comparison.
- 5-fold stratified cross-validation on the training split, final evaluation on a held-out
  test split (80:20, `random_state=42`).
- Insert: none (text/table only, full table on next slide).

### Slide 9 — Evaluation and Actual Results
- Show the real `reports/model_comparison.csv` table (accuracy, precision, recall, F1,
  ROC-AUC, CV F1 mean±std, per-class recall for all 5 models).
- Call out: KNN achieved highest 5-fold training CV F1 (0.8676 ± 0.0261),
  Test Accuracy of 85.37% (105/123), Test F1 of 0.9022, and ROC-AUC of 0.8477.
- Insert: `reports/figures/07_model_comparison.png`

### Slide 10 — Best-Model Selection & Protocol
- Model selection performed strictly on training data cross-validation (5-fold CV F1 with class-0 recall gate >= 0.25) before touching the test set.
- Decision threshold (0.7273) optimized via Youden's J statistic on training CV out-of-fold probabilities.
- Result: KNN selected methodologically without test-set leakage.
- Saved as `models/best_model_pipeline.joblib`, reloaded unchanged by the Flask app.
- Insert: `reports/figures/08_best_model_confusion_matrix.png`

### Slide 11 — Flask Interface and Sample Prediction
- Walk through the home page form, the 4 fictional demo profiles (2 Strong, 2 Weak), and a live prediction.
- Show clear separation between ML statistical prediction and bank rule-based affordability checks.
- Emphasise the on-page disclaimers, honest prediction scope (trained on housing loans; multi-product guidance), and verified document checklists.
- Insert: `screenshot_home_form.png` and `screenshot_result_eligible.png`.

### Slide 12 — Limitations, Ethics, Conclusion, and Future Work
- Limitations: small dataset (614 rows total; 123 test rows where 1 sample = ~0.813% accuracy); ML model scoped specifically to housing loans; no external credit bureau API integration.
- Ethics & Compliance: clear separation between statistical ML scores and deterministic debt-to-income policy overrides; never automated without human review.
- Conclusion: a complete, reproducible, leakage-safe pipeline with an honest, metric-justified best model (KNN, CV F1 = 0.8676, Test F1 = 0.9022, Test Accuracy = 85.37%).
- Future work: acquire empirical multi-product loan datasets (personal, vehicle, education, MSME) to expand statistical training beyond housing loans.
- Insert: none (text only).

---

## 2-minute demo script

> **[0:00–0:15] — Open on the home page.**
> "This is an educational loan-eligibility predictor. Right at the top you'll notice the
> disclaimer — this is a decision-support demo, not a real banking decision."
>
> **[0:15–0:40] — Click a fictional demo button (e.g. Profile 1).**
> "I'll use one of our built-in fictional example applicants rather than typing everything
> by hand — you can see the form auto-fill with a salaried applicant with a strong credit
> history."
>
> **[0:40–1:00] — Click "Predict Loan Eligibility".**
> "The app sends this to our already-trained KNN pipeline — it doesn't
> retrain anything live, it just runs the same preprocessing and model we trained offline."
>
> **[1:00–1:20] — On the result page.**
> "It predicts 'Eligible' with its statistical confidence score, and again reminds us this
> isn't a final bank decision."
>
> **[1:20–1:45] — Go back, click one of the weak fictional demo buttons (e.g. Profile 3).**
> "If I try our weak fictional example — no credit history, self-employed, lower income —
> the model flags this as higher risk: 'Not Eligible', with low confidence in
> approval."
>
> **[1:45–2:00] — Close.**
> "Under the hood, this is one of five models we trained and fairly compared — KNN
> won on training cross-validation F1-score, which we chose specifically because our dataset is
> imbalanced. Happy to take questions."

---

## 15 likely viva questions with short, accurate answers

1. **Why did you choose F1-score instead of accuracy to pick the best model?**
   Because the dataset is imbalanced (~69% Eligible / 31% Not Eligible); accuracy can look
   good just by favoring the majority class, while F1 balances precision and recall on the
   positive class.

2. **What is target leakage, and how did you avoid it?**
   Target leakage is when a feature indirectly encodes the outcome (e.g. a post-decision
   field). We dropped the only identifier column (`Loan_ID`) and confirmed the remaining
   columns are all pre-decision applicant details, so there's no leakage.

3. **Why do Logistic Regression and KNN need feature scaling, but Random Forest doesn't?**
   Logistic Regression and KNN are distance/gradient-magnitude sensitive, so unscaled
   income (thousands) would dominate over binary credit history. Tree-based models split on
   thresholds per feature independently, so scale doesn't affect them.

4. **How did you handle missing values?**
   Numeric columns use median imputation (robust to skew/outliers); categorical columns use
   most-frequent (mode) imputation — both fit only on the training split, inside the shared
   pipeline.

5. **Why is KNN the selected model here, not a more complex model like Gradient Boosting?**
   On 5-fold Stratified Cross-Validation strictly on training data ($N=491$), KNN with tuned
   $k=11$ achieved the highest mean cross-validation F1 score ($0.8676 \pm 0.0261$) while
   satisfying the non-eligible recall gate. When evaluated on the held-out test set ($N=123$),
   it achieved 85.37% accuracy and 0.9022 F1. Complex models on 491 samples showed slightly
   higher cross-validation variance.

6. **What does the confusion matrix for your best model show?**
   It shows true/false positives and negatives on the 123-row held-out test set for
   KNN predictions: 22 True Negatives, 16 False Positives, 2 False Negatives, and 83 True Positives — see `reports/figures/08_best_model_confusion_matrix.png`.

7. **How did you prevent data leakage between training and test sets during
   preprocessing?**
   The imputer/scaler/encoder are fit only inside `pipeline.fit(X_train, y_train)` — the
   test set (and any live Flask input) is only ever `.transform()`-ed, never used to compute
   imputation statistics.

8. **Why didn't you include a neural network (TensorFlow/Keras)?**
   With only 614 rows and 11 features, a neural network offers no realistic advantage over
   classical models here and risks overfitting; the brief explicitly allows leaving it out
   when size/justification don't support it.

9. **What does ROC-AUC measure, and why report it alongside F1?**
   ROC-AUC measures how well the model ranks positive vs. negative cases across all
   probability thresholds. We report it as a second, threshold-independent check alongside
   the threshold-based F1-score.

10. **How does the Flask app avoid retraining on every request?**
    `src/predict.py` loads the already-fitted pipeline once via `joblib.load(...)`
    (`lru_cache`-wrapped) at process start; `/predict` only calls `.predict()` /
    `.predict_proba()` on it.

11. **What happens if a user submits an unseen category value?**
    Server-side validation in `validate_and_coerce_input` rejects any value outside the
    known dropdown choices before it reaches the model; even so, the `OneHotEncoder` is
    built with `handle_unknown="ignore"` as a second layer of defense.

12. **What's the difference between your cross-validation F1 and your test-set F1?**
    CV F1 (5-fold, training split only) is a stability/variance check during model
    selection; test-set F1 is the single, final, honest number reported for each model
    since the test split was never touched during training or CV.

13. **Is this system fair to use for real lending decisions? Why or why not?**
    No — it's trained on a small, historical practice dataset with no fairness auditing,
    regulatory review, or human-in-the-loop process, so it must stay an educational
    decision-support demo, not a production lending tool.

14. **How would you improve this project given more time?**
    Use a larger/more recent dataset, add fairness audits across protected attributes,
    calibrate predicted probabilities, add authentication/logging for a real deployment, and
    possibly compare against a neural network once the dataset is large enough to justify
    it.

15. **Why did you pick an 80:20 split with `random_state=42` specifically?**
    80:20 is a standard split that leaves enough data to train five models plus 5-fold CV
    while keeping a meaningfully sized (123-row) held-out test set; `random_state=42` is
    fixed purely for reproducibility, not because of any property of the number itself.
