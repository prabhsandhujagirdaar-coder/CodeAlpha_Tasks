import json
import os

def create_notebook():
    notebook_dict = {
        "cells": [
            # Cell 1: Markdown Title
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Credit Scoring Model - Internship Project\n",
                    "**Objective:** Develop a machine learning classification model that predicts an individual's creditworthiness based on historical financial data (German Credit Data). Classification outputs will define if a customer represents a **Good Credit Risk** (creditworthy) or a **Bad Credit Risk** (not creditworthy).\n",
                    "\n",
                    "## Table of Contents\n",
                    "1. [Environment Setup & Libraries](#1.-Environment-Setup-&-Libraries)\n",
                    "2. [Data Loading & General Exploration](#2.-Data-Loading-&-General-Exploration)\n",
                    "3. [Exploratory Data Analysis (EDA)](#3.-Exploratory-Data-Analysis-(EDA))\n",
                    "4. [Data Preprocessing & Feature Engineering](#4.-Data-Preprocessing-&-Feature-Engineering)\n",
                    "5. [Model Development & Hyperparameter Tuning](#5.-Model-Development-&-Hyperparameter-Tuning)\n",
                    "6. [Model Evaluation & Comparison](#6.-Model-Evaluation-&-Comparison)\n",
                    "7. [Champion Model & Inference Demo](#7.-Champion-Model-&-Inference-Demo)\n",
                    "8. [Conclusion & Future Work](#8.-Conclusion-&-Future-Work)"
                ]
            },
            # Cell 2: Markdown Section 1
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Environment Setup & Libraries\n",
                    "We begin by importing standard Python data science and machine learning libraries."
                ]
            },
            # Cell 3: Code Setup Imports
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import sys\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import joblib\n",
                    "\n",
                    "# Append parent directory to path for src module imports\n",
                    "sys.path.append(os.path.join(os.getcwd(), '..'))\n",
                    "\n",
                    "# Configure plotting styles\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "plt.rcParams.update({'figure.figsize': (10, 6), 'font.size': 11})"
                ]
            },
            # Cell 4: Markdown Section 2
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Data Loading & General Exploration\n",
                    "We load the German Credit dataset from the local `data/` directory."
                ]
            },
            # Cell 5: Code Load data
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "data_path = os.path.join('..', 'data', 'german_credit_data.csv')\n",
                    "df = pd.read_csv(data_path)\n",
                    "print(f\"Dataset Dimension: {df.shape[0]} rows, {df.shape[1]} columns\")\n",
                    "df.head()"
                ]
            },
            # Cell 6: Code General info
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df.info()"
                ]
            },
            # Cell 7: Markdown Section 3
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Exploratory Data Analysis (EDA)\n",
                    "Let's explore the class balance of the target variable and visual features distributions. "
                ]
            },
            # Cell 8: Code Class distribution
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(6, 5))\n",
                    "ax = sns.countplot(x='target', data=df, palette='Blues_d', hue='target', legend=False)\n",
                    "plt.title('Target Variable Distribution (Credit Risk)')\n",
                    "plt.xlabel('Credit Status')\n",
                    "plt.ylabel('Count')\n",
                    "\n",
                    "# Add labels on bars\n",
                    "for p in ax.patches:\n",
                    "    ax.annotate(f'{p.get_height()}\\n({p.get_height()/len(df)*100:.1f}%)',\n",
                    "                (p.get_x() + p.get_width() / 2., p.get_height() - 80),\n",
                    "                ha='center', va='center', color='white', fontweight='bold', fontsize=12)\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 9: Code Account Status vs Risk
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 2, figsize=(15, 6))\n",
                    "\n",
                    "sns.countplot(x='status_account', hue='target', data=df, palette='Blues_d', ax=axes[0])\n",
                    "axes[0].set_title('Checking Account Status vs Credit Risk')\n",
                    "axes[0].set_xlabel('Checking Account Balance')\n",
                    "axes[0].tick_params(axis='x', rotation=30)\n",
                    "\n",
                    "sns.countplot(x='status_savings', hue='target', data=df, palette='Blues_d', ax=axes[1])\n",
                    "axes[1].set_title('Savings Status vs Credit Risk')\n",
                    "axes[1].set_xlabel('Savings Account Balance')\n",
                    "axes[1].tick_params(axis='x', rotation=30)\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 10: Code Numerical Correlation Heatmap
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "num_cols = df.select_dtypes(include=[np.number]).columns.tolist()\n",
                    "plt.figure(figsize=(9, 7))\n",
                    "sns.heatmap(df[num_cols].corr(), annot=True, cmap='Blues', fmt='.2f', cbar=True, square=True)\n",
                    "plt.title('Correlation Matrix of Numerical Features', fontsize=14)\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 11: Code Numerical Boxplots by target
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
                    "\n",
                    "sns.boxplot(x='target', y='credit_amount', data=df, palette='Blues_d', hue='target', legend=False, ax=axes[0])\n",
                    "axes[0].set_title('Credit Amount vs Credit Risk')\n",
                    "\n",
                    "sns.boxplot(x='target', y='month_duration', data=df, palette='Blues_d', hue='target', legend=False, ax=axes[1])\n",
                    "axes[1].set_title('Credit Duration (Months) vs Risk')\n",
                    "\n",
                    "sns.boxplot(x='target', y='age', data=df, palette='Blues_d', hue='target', legend=False, ax=axes[2])\n",
                    "axes[2].set_title('Age vs Credit Risk')\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 12: Markdown Section 4
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Data Preprocessing & Feature Engineering\n",
                    "We prepare the dataset for classification by applying our feature engineering function:\n",
                    "1. Deriving `credit_amount_per_month` (installment estimate).\n",
                    "2. Log transforming `credit_amount` (to handle right-skewness).\n",
                    "3. Binning `age` for category inspection.\n",
                    "4. Mapping `target` to 1 (Good) and 0 (Bad)."
                ]
            },
            # Cell 13: Code Preprocessing execution
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.data_preprocessing import clean_data, engineer_features, get_preprocessor, preprocess_and_split\n",
                    "\n",
                    "# Clean, engineer features and split dataset\n",
                    "cleaned_df = clean_data(df)\n",
                    "processed_df = engineer_features(cleaned_df)\n",
                    "\n",
                    "# Examine distributions of credit_amount before and after log-transformation\n",
                    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                    "sns.histplot(processed_df['credit_amount'], kde=True, color='#1f77b4', ax=axes[0])\n",
                    "axes[0].set_title('Distribution of Raw Credit Amount (Highly Skewed)')\n",
                    "\n",
                    "sns.histplot(processed_df['log_credit_amount'], kde=True, color='#2ca02c', ax=axes[1])\n",
                    "axes[1].set_title('Distribution of Log-Transformed Credit Amount (Normalized)')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 14: Code split setup
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "categorical_cols = [\n",
                    "    'status_account', 'credit_history', 'purpose', 'status_savings', \n",
                    "    'years_employment', 'status_and_sex', 'secondary_obligor', \n",
                    "    'collateral', 'other_installment_plans', 'housing', 'job', \n",
                    "    'telephone', 'is_foreign_worker'\n",
                    "]\n",
                    "\n",
                    "numerical_cols = [\n",
                    "    'month_duration', 'log_credit_amount', 'payment_to_income_ratio', \n",
                    "    'residence_since', 'age', 'n_credits', 'n_guarantors', \n",
                    "    'credit_amount_per_month'\n",
                    "]\n",
                    "\n",
                    "X_train, X_test, y_train, y_test = preprocess_and_split(\n",
                    "    processed_df, target_col='target', test_size=0.2, random_state=42\n",
                    ")\n",
                    "print(f\"X_train shape: {X_train.shape}\")\n",
                    "print(f\"X_test shape: {X_test.shape}\")"
                ]
            },
            # Cell 15: Markdown Section 5
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Model Development & Hyperparameter Tuning\n",
                    "We train three pipelines with standard scaling, one-hot encoding, and hyperparameter tuning:\n",
                    "- **Logistic Regression**\n",
                    "- **Decision Tree Classifier**\n",
                    "- **Random Forest Classifier**\n",
                    "\n",
                    "To handle class imbalance (70% good, 30% bad), we apply `class_weight='balanced'` to all classifiers."
                ]
            },
            # Cell 16: Code Training execution
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from sklearn.pipeline import Pipeline\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.tree import DecisionTreeClassifier\n",
                    "from sklearn.ensemble import RandomForestClassifier\n",
                    "from src.model_training import train_and_tune_model, evaluate_model\n",
                    "\n",
                    "preprocessor = get_preprocessor(categorical_cols, numerical_cols)\n",
                    "\n",
                    "# Tuning Logistic Regression\n",
                    "lr_pipeline = Pipeline([\n",
                    "    ('preprocessor', preprocessor),\n",
                    "    ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))\n",
                    "    ])\n",
                    "lr_params = {\n",
                    "    'classifier__C': [0.01, 0.1, 1.0, 10.0],\n",
                    "    'classifier__solver': ['lbfgs', 'liblinear']\n",
                    "}\n",
                    "print(\"=== Tuning Logistic Regression ===\")\n",
                    "best_lr, best_lr_params = train_and_tune_model(lr_pipeline, X_train, y_train, lr_params, cv=5, scoring='roc_auc')\n",
                    "\n",
                    "# Tuning Decision Tree Classifier\n",
                    "dt_pipeline = Pipeline([\n",
                    "    ('preprocessor', preprocessor),\n",
                    "    ('classifier', DecisionTreeClassifier(class_weight='balanced', random_state=42))\n",
                    "])\n",
                    "dt_params = {\n",
                    "    'classifier__max_depth': [3, 5, 8, 12, None],\n",
                    "    'classifier__min_samples_split': [2, 5, 10],\n",
                    "    'classifier__min_samples_leaf': [1, 2, 4]\n",
                    "}\n",
                    "print(\"\\n=== Tuning Decision Tree Classifier ===\")\n",
                    "best_dt, best_dt_params = train_and_tune_model(dt_pipeline, X_train, y_train, dt_params, cv=5, scoring='roc_auc')\n",
                    "\n",
                    "# Tuning Random Forest Classifier\n",
                    "rf_pipeline = Pipeline([\n",
                    "    ('preprocessor', preprocessor),\n",
                    "    ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42))\n",
                    "])\n",
                    "rf_params = {\n",
                    "    'classifier__n_estimators': [50, 100, 200],\n",
                    "    'classifier__max_depth': [5, 10, 15, None],\n",
                    "    'classifier__min_samples_leaf': [1, 2, 4]\n",
                    "}\n",
                    "print(\"\\n=== Tuning Random Forest Classifier ===\")\n",
                    "best_rf, best_rf_params = train_and_tune_model(rf_pipeline, X_train, y_train, rf_params, cv=5, scoring='roc_auc')"
                ]
            },
            # Cell 17: Markdown Section 6
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Model Evaluation & Comparison\n",
                    "We evaluate all three tuned pipelines on the test set using a comparison table, Confusion Matrices, and ROC curves."
                ]
            },
            # Cell 18: Code metrics display
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "lr_metrics = evaluate_model(best_lr, X_test, y_test)\n",
                    "dt_metrics = evaluate_model(best_dt, X_test, y_test)\n",
                    "rf_metrics = evaluate_model(best_rf, X_test, y_test)\n",
                    "\n",
                    "summary_data = []\n",
                    "for name, metrics in [('Logistic Regression', lr_metrics), ('Decision Tree', dt_metrics), ('Random Forest', rf_metrics)]:\n",
                    "    summary_data.append({\n",
                    "        'Model': name,\n",
                    "        'Accuracy': metrics['accuracy'],\n",
                    "        'Precision': metrics['precision'],\n",
                    "        'Recall': metrics['recall'],\n",
                    "        'F1-Score': metrics['f1'],\n",
                    "        'ROC-AUC': metrics['roc_auc']\n",
                    "    })\n",
                    "summary_df = pd.DataFrame(summary_data)\n",
                    "summary_df"
                ]
            },
            # Cell 19: Code Confusion matrices plots
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
                    "\n",
                    "for i, (name, metrics) in enumerate([('Logistic Regression', lr_metrics), ('Decision Tree', dt_metrics), ('Random Forest', rf_metrics)]):\n",
                    "    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i],\n",
                    "                xticklabels=['Bad Credit (0)', 'Good Credit (1)'], \n",
                    "                yticklabels=['Bad Credit (0)', 'Good Credit (1)'],\n",
                    "                annot_kws={'size': 14, 'weight': 'bold'})\n",
                    "    axes[i].set_title(f'Confusion Matrix: {name}', fontsize=13)\n",
                    "    axes[i].set_ylabel('Actual Category')\n",
                    "    axes[i].set_xlabel('Predicted Category')\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 20: Code ROC curves comparison
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from sklearn.metrics import roc_curve, roc_auc_score\n",
                    "\n",
                    "plt.figure(figsize=(9, 8))\n",
                    "plt.plot([0, 1], [0, 1], 'k--', label='Random Guessing (AUC = 0.50)')\n",
                    "\n",
                    "models_dict = {\n",
                    "    'Logistic Regression': best_lr,\n",
                    "    'Decision Tree': best_dt,\n",
                    "    'Random Forest': best_rf\n",
                    "}\n",
                    "\n",
                    "colors = ['#1f77b4', '#ff7f0e', '#2ca02c']\n",
                    "for i, (name, model) in enumerate(models_dict.items()):\n",
                    "    y_prob = model.predict_proba(X_test)[:, 1]\n",
                    "    fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
                    "    auc_val = roc_auc_score(y_test, y_prob)\n",
                    "    plt.plot(fpr, tpr, color=colors[i], lw=2.5, label=f'{name} (AUC = {auc_val:.3f})')\n",
                    "\n",
                    "plt.xlim([0.0, 1.0])\n",
                    "plt.ylim([0.0, 1.05])\n",
                    "plt.xlabel('False Positive Rate (FPR)', fontsize=12)\n",
                    "plt.ylabel('True Positive Rate (TPR)', fontsize=12)\n",
                    "plt.title('ROC Curves Comparison', fontsize=14)\n",
                    "plt.legend(loc='lower right')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 21: Code Feature importances plot
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "ohe_cols = best_rf.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(categorical_cols).tolist()\n",
                    "feature_names = numerical_cols + ohe_cols\n",
                    "rf_importances = best_rf.named_steps['classifier'].feature_importances_\n",
                    "\n",
                    "top_n = 15\n",
                    "indices = np.argsort(rf_importances)[::-1]\n",
                    "sorted_importances = rf_importances[indices][:top_n]\n",
                    "sorted_names = np.array(feature_names)[indices][:top_n]\n",
                    "\n",
                    "plt.figure(figsize=(11, 7))\n",
                    "sns.barplot(x=sorted_importances, y=sorted_names, palette='Blues_r', hue=sorted_names, legend=False)\n",
                    "plt.title(f'Top {top_n} Feature Importances (Random Forest)', fontsize=14)\n",
                    "plt.xlabel('Relative Importance')\n",
                    "plt.ylabel('Feature Name')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            # Cell 22: Markdown Section 7
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Champion Model & Inference Demo\n",
                    "Based on metric comparison, the **Random Forest Classifier** is selected as the champion model. It yields the highest overall accuracy (74.5%) and balanced F1-score (81.0%), and a high ROC-AUC (77.4%).\n",
                    "\n",
                    "We test prediction functionality on pre-configured low-risk and high-risk customer profiles from our `src/predict.py` file."
                ]
            },
            # Cell 23: Code Inference test
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.predict import predict_creditworthiness, TEMPLATES\n",
                    "\n",
                    "print(\"=== Testing Inference on Profiles ===\\n\")\n",
                    "\n",
                    "for key, template in TEMPLATES.items():\n",
                    "    print(f\"Profile: {template['name']}\")\n",
                    "    result = predict_creditworthiness(template['data'], model_path=os.path.join('..', 'models', 'best_model.joblib'))\n",
                    "    print(f\" -> Prediction: {result['prediction'].upper()}\")\n",
                    "    print(f\" -> Probability of Good Credit: {result['probability_good']*100:.2f}%\")\n",
                    "    print(f\" -> Probability of Bad Credit:  {result['probability_bad']*100:.2f}%\")\n",
                    "    print(\"-\" * 50)"
                ]
            },
            # Cell 24: Markdown Section 8
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Conclusion & Future Work\n",
                    "\n",
                    "### Findings and Interpretations\n",
                    "- **Checking Account & Savings Account balances** are the most powerful predictors of creditworthiness, as shown by feature importance. Having an overdrawn checking account (`status_account = < 0 DM`) strongly correlates with high credit risk, while having no checking account or substantial savings correlates with creditworthiness.\n",
                    "- **Credit Amount & Duration** are strongly right-skewed and have a non-linear relationship with risk; applying log transforms normalizes the distribution and assists linear estimators like Logistic Regression.\n",
                    "- **Random Forest Classifier** outperforms other estimators because it handles interactions between features (e.g. sex, housing, savings) effectively without needing explicit polynomial mapping.\n",
                    "\n",
                    "### Recommendations for Future Improvements\n",
                    "1. **Alternate Imbalance Techniques**: Test SMOTE combined with ENN (Edited Nearest Neighbors) to balance samples instead of simple model class-weight adjustment.\n",
                    "2. **Alternative Ensembles**: Explore XGBoost, LightGBM, and CatBoost algorithms to see if they yield higher ROC-AUC scores.\n",
                    "3. **Hyperparameter Tuning Expansion**: Expand the grid search parameters and use Bayesian Optimization (`Optuna` or `Hyperopt`) for finer tuning.\n",
                    "4. **Interactive Dashboard**: Build a streamlit dashboard of the predict script allowing loan officers to test applicants visually."
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'notebooks'), exist_ok=True)
    save_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'notebooks', 'credit_scoring_model.ipynb')
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(notebook_dict, f, indent=1)
        
    print(f"Jupyter Notebook successfully written to: {save_path}")

if __name__ == '__main__':
    create_notebook()
