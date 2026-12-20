# Defence Outline: Bank Customer Churn Prediction

## 1. Problem & Data (1 min)
- **Task:** Predict whether a bank customer will leave (`Exited = 1`) or stay (`Exited = 0`).
- **Value:** Keeping an existing client is cheaper than acquiring a new one; the bank can contact high-risk clients early.
- **Data:** 10,000 customers, 18 columns (0 missing values, 0 duplicates).
- **Imbalance:** 79.6% stayed, 20.4% exited.

## 2. Leakage Check & Split (1 min)
- **Data leakage detected:** `Complain` matches `Exited` in 99.86% of rows (2,034 / 2,038 churners). Dropped `Complain` and ID columns (`RowNumber`, `CustomerId`, `Surname`).
- **Split:** 80% Train (8,000) / 20% untouched Test (2,000), stratified (`SEED = 42`).
- **No fold leakage:** All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`) is inside a `scikit-learn` `Pipeline` fit only on each training fold during 5-fold Stratified CV.

## 3. Metric, Baseline & Model Comparison (1.5 min)
- **Primary metric:** F1-score for class `1` (higher is better) because accuracy is misleading on imbalanced data.
- **5-fold CV results:**
  - Baseline (`most_frequent`): **F1 = 0.0000** (Accuracy = 79.62%, catches 0 churners)
  - Logistic Regression: **F1 = 0.3069 ± 0.0180** (misses non-linear `NumOfProducts` & `Age`)
  - KNN (`k=5`): **F1 = 0.4538 ± 0.0210**
  - Random Forest (`max_depth=10`): **F1 = 0.5559 ± 0.0206**
- **Consequential setting (`max_depth`):** `5` underfits (`0.4477`), while `10` (`0.5559`) and `None` (`0.5669`) perform much better.

## 4. Paper Adaptation & Robustness Check — A Level (2 min)
- **Paper:** Chen, Liaw & Breiman (2004), *Using Random Forest to Learn Imbalanced Data* (UC Berkeley Tech Report 666).
- **Idea:** Weighted Random Forest (`class_weight='balanced'`) applies a heavier penalty for missing rare churners.
- **100% Train CV:** F1 rose from `0.5559` to **`0.6109`** (+0.055), Recall jumped from `42.8%` to **`59.6%`**, Precision dropped (`79.5% → 62.7%`) as expected, and fold std decreased (`0.0206 → 0.0112`).
- **30% Train Robustness Check:** Weighted RF still wins on mean F1 (`0.5037` vs `0.4807`) and Recall (`40.5%` vs `34.6%`), but variance grows (`Std: 0.0467` vs `0.0281`) because fewer rows amplify noise.

## 5. Final Held-Out Result & Limitation (1.5 min)
- **Selected model (by CV):** Weighted Random Forest (`n_estimators=200, max_depth=10, class_weight='balanced'`).
- **Untouched Test (2,000 rows):** **F1 = 0.6424**, Recall = `0.6716`, Precision = `0.6157`, Accuracy = `0.8475` (`TP=274, FN=134, FP=171, TN=1421`).
- **Group Error Analysis & Limitation:**
  - Strong on age `50+` (`n=238`, F1=`0.8122`, Recall=`84.6%`), weak on `<35` (`n=812`, F1=`0.2588`, Recall=`18.6%`, 48 missed churners).
  - Reason: `Age` is the top feature; young active clients with 1–2 products look low-risk in static snapshots. Time-based activity features are needed to catch them early.

## 6. Live Demo Plan
1. Open the submitted GitHub commit and `PROJECT.md`.
2. Walk through `bank_churn_project.ipynb`: `Complain` leakage crosstab (Block 1), `Pipeline` & CV table (Blocks 3–4), Paper comparison chart (Block 6), and Held-out Test + Group Errors (Blocks 7–8).
