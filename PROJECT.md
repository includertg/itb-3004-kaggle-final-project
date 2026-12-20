# Project report

## Submission details

- Project title: Bank Customer Churn Prediction with Weighted Random Forest
- Target level (A, B, or D): A
- Kaggle competition or dataset URL: https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn
- Repository URL: https://github.com/includertg/itb-3004-kaggle-final-project

Follow the submission steps in [README.md](README.md).

## Prediction task and data

- **Prediction question:** Can we predict whether a bank customer will leave the bank (`Exited = 1`) or stay (`Exited = 0`) based on account and demographic features?
- **Intended use:** A bank retention team can use the model to identify high-risk customers early and offer targeted retention actions (e.g., fee waivers, loyalty bonuses, or personal outreach) before account closure.
- **Target variable:** `Exited` (binary classification: `0` = stayed, `1` = exited).
- **Unit of observation:** One individual bank customer account (10,000 rows, 18 columns).
- **Source terms and redistribution:** Hosted on Kaggle by Radheshyam Kollipara with license listed as `Other (specified in description)`. To respect data redistribution terms, the raw CSV file is **not committed** to this public repository (excluded in `.gitignore`).
- **How to obtain the data:**
  1. Go to https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn and sign in to Kaggle.
  2. Download `archive.zip` and extract `Customer-Churn-Records.csv`.
  3. Place the file at `data/Customer-Churn-Records.csv` in the repository root, or run the notebook on Kaggle with the dataset attached.

## Data preparation and split

- **Important data issues found during EDA:**
  - **Missing values & duplicates:** 0 missing values and 0 duplicate rows across all 10,000 records.
  - **Class imbalance:** `Exited = 0` accounts for 79.6% (7,962 customers) and `Exited = 1` accounts for 20.4% (2,038 customers).
  - **Target leakage (`Complain`):** A crosstab of `Complain` vs `Exited` showed 99.86% agreement (2,034 of 2,038 churned customers had `Complain = 1`, while only 10 stayed customers did). Because complaints are often recorded at or right before account closure, keeping `Complain` causes severe data leakage and prevents realistic early churn prediction.
  - **Non-predictive identifiers:** `RowNumber`, `CustomerId`, and `Surname` carry no generalizable signal and risk overfitting.
  - **Non-linear patterns:** Churn rises sharply for customers with 3–4 products (83%–100%) compared to 2 products (~8%); churners are older (median age ~45 vs ~36); Germany has roughly double the churn rate (~32%) of France and Spain (~16%–17%).
- **How issues were handled:**
  - Dropped `RowNumber`, `CustomerId`, `Surname`, and the leakage column `Complain` before modeling (13 features remaining).
  - Normalized `Card Type` text (`strip().upper()`) and applied `OrdinalEncoder` (`SILVER < GOLD < PLATINUM < DIAMOND`) to preserve card tier order.
  - Applied `OneHotEncoder(handle_unknown='ignore')` to `Geography` and `Gender`.
  - Applied `SimpleImputer(strategy='median')` and `StandardScaler()` to numerical features.
- **Split strategy and sizes:**
  - Stratified 80/20 split (`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`): **8,000 training** rows and **2,000 untouched test** rows.
  - Justification: There is no timestamp column (a time-based split is impossible) and each row represents a unique customer (no repeated user groups), so stratified random splitting preserves the 79.6% / 20.4% class ratio.
- **Leakage prevention:**
  - Removed `Complain` prior to splitting.
  - Wrapped all preprocessing (`ColumnTransformer`) and each classifier inside a `scikit-learn` `Pipeline`. During 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` CV on `X_train`, all imputers, scalers, and encoders were fit strictly inside each training fold.
  - The 2,000-row test split remained untouched during model selection and tuning and was evaluated only once at the end.

## Metric, baseline, and experiments

- **Metric choice and direction:** **F1-score** for the positive class (`Exited = 1`), **higher is better**. Because 79.6% of customers stay, accuracy is misleading (the trivial baseline scores 79.62% accuracy while detecting 0 churners). F1 balances Precision (limiting wasted retention offers) and Recall (catching churning customers). Precision, Recall, and Accuracy are also reported for context.
- **Baseline and model family comparison (5-fold Stratified CV on 8,000 training rows):**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | F1 Mean | F1 Std | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`DummyClassifier`, most frequent) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7962 |
| Logistic Regression (`max_iter=1000`) | 0.3304 | 0.2787 | 0.3204 | 0.2972 | 0.3077 | 0.3069 | 0.0180 | 0.5933 | 0.2074 | 0.8092 |
| KNN (`k=5`) | 0.4440 | 0.4294 | 0.4671 | 0.4405 | 0.4880 | 0.4538 | 0.0210 | 0.6510 | 0.3485 | 0.8291 |
| Random Forest (`n_estimators=200, max_depth=10`) | 0.5709 | 0.5584 | 0.5545 | 0.5182 | 0.5778 | 0.5559 | 0.0206 | 0.7949 | 0.4276 | 0.8609 |

- **Consequential modelling choice (`max_depth` on Random Forest, `n_estimators=200` and `class_weight=None` fixed):**

| Setting | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | F1 Mean | F1 Std | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `max_depth=5` | 0.4956 | 0.4378 | 0.4505 | 0.4296 | 0.4249 | 0.4477 | 0.0255 | 0.8651 | 0.3025 | 0.8482 |
| `max_depth=10` | 0.5709 | 0.5584 | 0.5545 | 0.5182 | 0.5778 | 0.5559 | 0.0206 | 0.7949 | 0.4276 | 0.8609 |
| `max_depth=None` | 0.5781 | 0.5720 | 0.5458 | 0.5534 | 0.5855 | 0.5669 | 0.0150 | 0.7801 | 0.4454 | 0.8614 |

- **Variation and model selection:**
  - Fold-to-fold F1 standard deviation across trained models ranged from `0.0150` to `0.0255`. Random Forest outperformed Logistic Regression (`+0.2490` F1) and KNN (`+0.1021` F1) because decision trees capture non-linear interactions such as `NumOfProducts` and `Age`.
  - Shallow trees (`max_depth=5`) underfit with low Recall (`0.3025`), while `max_depth=10` and `None` raised F1 by over `+0.10`.
  - Adding class weighting from Chen et al. (2004) (`class_weight='balanced'`, reported in the paper section below) increased 5-fold CV F1 to **0.6109 ± 0.0112** — the highest F1 and lowest fold variance of all tested models. Based strictly on this validation evidence, **Weighted Random Forest (`n_estimators=200, max_depth=10, class_weight='balanced'`)** was selected as the final model.

## Final result and limitations

- **Held-out test setup:** The selected `Pipeline` was fit once on all 8,000 training rows and evaluated once on the untouched 2,000-row test split.
- **Held-out test results (`n = 2,000`):**
  - **F1-score:** `0.6424`
  - **Precision:** `0.6157`
  - **Recall:** `0.6716`
  - **Accuracy:** `0.8475`
  - **Confusion Matrix:** `TN = 1421`, `FP = 171`, `FN = 134`, `TP = 274`.
  - **Top 6 features:** `Age`, `NumOfProducts`, `Balance`, `EstimatedSalary`, `CreditScore`, `Point Earned`.
- **Supporting charts and error analysis:** Blocks 6, 7, and 8 in [bank_churn_project.ipynb](bank_churn_project.ipynb).
- **Group error comparison on held-out test set:**

*By Geography:*

| Group | Sample Size (`n`) | Actual Churn % | F1 | Precision | Recall | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| France | 1,011 | 17.3% | 0.6118 | 0.6303 | 0.5943 | 61 | 71 |
| Germany | 499 | 30.1% | 0.6854 | 0.5922 | 0.8133 | 84 | 28 |
| Spain | 490 | 16.9% | 0.6115 | 0.6486 | 0.5783 | 26 | 35 |

*By Age Group:*

| Group | Sample Size (`n`) | Actual Churn % | F1 | Precision | Recall | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<35` | 812 | 7.3% | 0.2588 | 0.4231 | 0.1864 | 15 | 48 |
| `35-50` | 950 | 25.2% | 0.6308 | 0.5667 | 0.7113 | 130 | 69 |
| `50+` | 238 | 46.2% | 0.8122 | 0.7815 | 0.8455 | 26 | 17 |

- **Failure cases and limitations:**
  - **Young customer blind spot (key failure case):** For customers aged `<35` (`n = 812`), Recall drops to `0.1864` (48 of 59 churners missed) vs `0.8455` for `50+` (`n = 238`). Concrete missed churners (False Negatives) include customer `#3969` (Spain, Age 27, Balance 113,873.22, 1 product, active) and `#2560` (Spain, Age 30, Balance 0.00, 1 product, inactive). Because `Age` is the dominant split feature, young customers with 1–2 products look low-risk to the forest and leave for reasons absent from static profile data (such as moving or switching to a competitor app).
  - **Regional trade-off:** Germany (`n = 499`, 30.1% churn) reaches high Recall (`0.8133`) with lower Precision (`0.5922`, 84 false alarms), while France (`n = 1,011`) and Spain (`n = 490`) miss ~41%–42% of churners.
  - **Data limitation:** The dataset contains static snapshots without behavioral time-series features (e.g., declining monthly transactions or app logins), limiting early detection among younger active customers.
- **Kaggle result link:** N/A (public Kaggle dataset without a live competition leaderboard).

## Reproduction steps

1. **Environment setup (Python 3.13.18):** Create a virtual environment (`python -m venv .venv`), activate it (`source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\activate` on Windows), and install dependencies via `pip install -r requirements.txt`.
2. **Data placement:** Download `Customer-Churn-Records.csv` from https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn and place it at `data/Customer-Churn-Records.csv` (or attach the dataset directly in Kaggle Notebooks).
3. **Notebook order:** Open [bank_churn_project.ipynb](bank_churn_project.ipynb) and run all cells sequentially from Block 1 to Block 9 (`Run All`).
4. **Random seed:** `SEED = 42` is fixed across `train_test_split`, `StratifiedKFold`, and all models.

## Sources and assistance

- **Dataset:** Radheshyam Kollipara, *Bank Customer Churn*, Kaggle (https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn).
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.
- **Research paper:** Chen, C., Liaw, A., & Breiman, L. (2004). *Using Random Forest to Learn Imbalanced Data*, Technical Report 666, Department of Statistics, UC Berkeley.
- **Assistance:** AI assistant (Gemini) was used to structure the project checklist, refine `scikit-learn` `Pipeline` and group-error code templates, and polish English wording in the report. All experiments were run, verified, and interpreted by the student in [bank_churn_project.ipynb](bank_churn_project.ipynb).

## Defence materials

- Defence deck / demo outline: [defence_outline.md](defence_outline.md)

## Related machine learning paper (A level)

- **Citation and link:** Chen, C., Liaw, A., & Breiman, L. (2004). *Using Random Forest to Learn Imbalanced Data*. Technical Report 666, Department of Statistics, University of California, Berkeley. https://statistics.berkeley.edu/sites/default/files/tech-reports/666.pdf
- **Research question:** Why does standard Random Forest underperform on the minority class in imbalanced datasets, and how can Random Forest be modified to detect rare cases more effectively?
- **Main method:** The authors introduce **Weighted Random Forest (WRF)** (alongside Balanced Random Forest), which assigns a higher misclassification cost (class weight) to the minority class both inside the Gini split criterion and during leaf voting.
- **Key finding and limitation:** WRF substantially improves minority-class Recall (True Positive Rate) compared to standard Random Forest. However, stronger minority weights increase false positives (lowering Precision and sometimes overall Accuracy) and can increase sensitivity to noise on small samples.
- **Implemented idea and hypothesis:**
  - **Code link:** Block 6 in [bank_churn_project.ipynb](bank_churn_project.ipynb).
  - **Idea:** Run a controlled comparison of standard Random Forest (`class_weight=None`) vs Weighted Random Forest (`class_weight='balanced'`) while keeping `n_estimators=200`, `max_depth=10`, preprocessing `Pipeline`, and 5-fold CV identical.
  - **Hypothesis:** Setting `class_weight='balanced'` (~4x penalty for missing churners) will substantially increase Recall and F1-score for `Exited = 1`, while lowering Precision and slightly reducing overall Accuracy.
- **Controlled comparison (100% training data, `n = 8,000`, 5-fold CV):**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | F1 Mean | F1 Std | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard RF (`class_weight=None`) | 0.5709 | 0.5584 | 0.5545 | 0.5182 | 0.5778 | 0.5559 | 0.0206 | 0.7949 | 0.4276 | 0.8609 |
| Weighted RF (`class_weight='balanced'`) | 0.5968 | 0.6156 | 0.6287 | 0.6016 | 0.6120 | **0.6109** | **0.0112** | 0.6272 | **0.5957** | 0.8455 |

- **Robustness check (30% training data, `n = 2,400`, stratified, 5-fold CV):**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | F1 Mean | F1 Std | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard RF (30% data) | 0.4317 | 0.4681 | 0.4930 | 0.5072 | 0.5035 | 0.4807 | 0.0281 | 0.7904 | 0.3455 | 0.8479 |
| Weighted RF (30% data) | 0.4416 | 0.4605 | 0.5283 | 0.5696 | 0.5185 | **0.5037** | 0.0467 | 0.6679 | **0.4048** | 0.8379 |

- **What our results say about the paper:**
  - **Agreement (100% data):** Weighted RF strongly confirms Chen et al. (2004): Recall increased by `+16.8` percentage points (`0.4276 → 0.5957`), F1 improved by `+0.0550` (`0.5559 → 0.6109`), and fold variance dropped (`Std: 0.0206 → 0.0112`), with the expected trade-off in Precision (`0.7949 → 0.6272`) and Accuracy (`0.8609 → 0.8455`).
  - **Nuance under scarce data (30% data):** Weighted RF still led on mean F1 (`+0.0230`) and Recall (`+0.0593`), so the core benefit holds. However, the margin shrank by more than half, Fold 2 slightly favored Standard RF (`0.4605` vs `0.4681`), and variance increased (`Std: 0.0467` vs `0.0281`), matching the paper's caution that heavy class weights amplify noise when fewer training samples are available.
