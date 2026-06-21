# Credit Scoring Model - Machine Learning Project

An internship-level machine learning project designed to evaluate and predict an applicant's creditworthiness. This model classifies applicants into two categories: **Good Credit Risk** (creditworthy, likely to repay) or **Bad Credit Risk** (not creditworthy, likely to default). 

---

## 📌 Problem Statement

Credit scoring is a critical task for financial institutions. When evaluating a loan applicant, lenders face two primary risks:
1. **Type I Error (Falsely Rejecting a Good Applicant):** The bank misses out on interest income from a creditworthy customer.
2. **Type II Error (Falsely Approving a Bad Applicant):** The bank approves a customer who defaults, resulting in significant capital loss.

Since Type II errors are far more costly than Type I errors, credit scoring models must prioritize high **Recall on the "Bad" (default) class** or maintain a balanced **F1-Score / ROC-AUC** rather than simply focusing on overall Accuracy. 

This project implements a complete machine learning pipeline—from exploratory data analysis (EDA) and feature engineering to cross-validated model tuning and evaluation—to develop an optimized classifier using the **German Credit dataset**.

---

## 📊 Dataset Description

The project uses the publicly available **German Credit Dataset** (`german_credit_data.csv`), which consists of 1,000 credit applicants and 20 features (7 numerical, 13 categorical).

### Features Overview
* **Financial Attributes:** `status_account` (Checking balance), `status_savings` (Savings balance), `credit_amount` (Loan amount), `payment_to_income_ratio` (Installment rate in % of income), `other_installment_plans` (Other bank/store plans), `secondary_obligor` (Co-applicants/guarantors).
* **Credit Details:** `month_duration` (Loan term), `credit_history` (Previous credit ratings), `purpose` (Loan purpose), `n_credits` (Existing credits at this bank).
* **Personal Attributes:** `age` (Applicant age), `status_and_sex` (Combined marital status & sex), `years_employment` (Employment duration), `housing` (Own, rent, or free), `job` (Job class/qualification), `telephone`, `is_foreign_worker`.
* **Target:** `target` (Binary classification: `good` (700 records, 70%) or `bad` (300 records, 30%)).

---

## 📁 Project Structure

```text
credit-scoring-model/
├── data/
│   └── german_credit_data.csv         # Extracted dataset
├── models/
│   └── best_model.joblib              # Serialized champion pipeline (preprocessor + classifier)
├── notebooks/
│   └── credit_scoring_model.ipynb     # Complete, executed walk-through Jupyter notebook
├── reports/
│   └── figures/                       # High-resolution saved plots
│       ├── correlation_heatmap.png
│       ├── confusion_matrix_logistic_regression.png
│       ├── confusion_matrix_decision_tree.png
│       ├── confusion_matrix_random_forest.png
│       ├── roc_curve_comparison.png
│       └── feature_importances_random_forest.png
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py          # Data cleaning, engineering, preprocessing pipeline
│   ├── model_training.py              # Hyperparameter tuning, plotting helper functions
│   ├── train_pipeline.py              # Main training script orchestrating the pipeline
│   └── predict.py                     # Inference script with interactive CLI prediction
├── README.md                          # Project documentation
├── requirements.txt                   # Dependency list
└── archive.zip                        # Original zipped dataset
```

---

## ⚙️ Installation & Setup

1. **Clone the repository** and navigate to the project directory:
   ```bash
   cd "CodeAlpha_Credit Scoring Model"
   ```

2. **Install the required packages** (using your Python environment):
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Running the Project

### 1. Training Pipeline
To run the complete preprocessing, grid-search tuning, model evaluation, and plot generation:
```bash
python src/train_pipeline.py
```
This trains all models, prints the performance comparison, creates visual reports in `reports/figures/`, and serializes the best model to `models/best_model.joblib`.

### 2. Interactive Prediction CLI
You can test the trained model interactively or use pre-set low/high-risk profiles:
```bash
python src/predict.py
```

*Example CLI Prediction Output:*
```text
=============================================
                 PREDICTION RESULT
=============================================
Applicant Classification:  GOOD
---------------------------------------------
Probability - CREDITWORTHY (Good):  80.68%
Probability - RISK (Bad):           19.32%
=============================================
Decision Recommendation: APPROVE CREDIT APPLICATION
=============================================
```

---

## 🛠️ Methodology & Preprocessing Pipeline

1. **Data Cleaning:** Removed duplicates and handled missing values using median/mode imputation inside pipelines (ensuring zero data leakage).
2. **Feature Engineering:**
   * **Derived Features:** Created `credit_amount_per_month` (credit amount divided by duration) to estimate monthly repayment burden.
   * **Outliers & Distribution:** Applied a log-transform (`log_credit_amount = np.log1p(credit_amount)`) to fix the extreme right-skewness of raw credit amounts.
3. **Pipeline Preprocessing:**
   * **Numerical Features:** Imputed using median, then normalized using `StandardScaler`.
   * **Categorical Features:** Imputed using mode, then encoded using `OneHotEncoder(drop='first', sparse_output=False)` to prevent collinearity issues.
4. **Imbalance Mitigation:** Adjusted model loss weights to `class_weight='balanced'` in all classifiers to penalize incorrect predictions on the minority "Bad" risk class (30%).
5. **Model Tuning:** Executed **GridSearchCV** with stratified 5-fold cross-validation, optimizing for the **ROC-AUC** metric.

---

## 📊 Model Comparison and Selection

The following evaluation statistics were obtained on the test set (20% split, stratified):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.7450** | **0.8450** | **0.7786** | **0.8104** | **0.7737** |
| Logistic Regression | 0.6950 | 0.8376 | 0.7000 | 0.7626 | 0.7636 |
| Decision Tree | 0.6000 | 0.9167 | 0.4714 | 0.6226 | 0.6983 |

### Model Selection Decision (Champion Model)
The **Random Forest Classifier** is selected as the champion model.
* It achieves the highest overall accuracy (**74.5%**) and test F1-score (**81.0%**).
* Crucially, its **Recall (77.86%)** is superior, which minimizes lending risks by catching the majority of bad applicants.
* Random Forest also scores the highest ROC-AUC (**77.37%**), showing excellent classification boundary separation.

---

## 📈 Visual Reports and Insights

All generated charts are located in `reports/figures/`:
* **Correlation Heatmap:** Visualizes relations between credit amount, age, installment rate, and duration.
* **Confusion Matrices:** Displays True Positives/Negatives and False Positives/Negatives for each model.
* **ROC Curves:** Overlays the True Positive vs. False Positive Rates of all models, illustrating the Random Forest's superior AUC.
* **Feature Importances:** Highlights that checking account balance (`status_account`), savings status (`status_savings`), log credit amount, age, and loan duration are the strongest predictors of creditworthiness.

---

## 🔮 Future Enhancements

1. **Dashboard Interface:** Develop a Streamlit application allowing users to input applicant details in a slider/dropdown-based web interface.
2. **Advanced Boosting Ensembles:** Test gradient-boosted trees like XGBoost, LightGBM, or CatBoost.
3. **Advanced Imbalance Handling:** Explore combining SMOTE (oversampling) and Tomek Links (undersampling) rather than adjusting internal class-weights.
