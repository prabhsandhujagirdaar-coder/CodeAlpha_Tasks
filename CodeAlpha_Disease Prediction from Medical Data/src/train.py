"""
src/train.py
Author: CodeAlpha Intern
Description: This script loads the Heart Disease dataset, performs data preprocessing,
             trains and tunes three Machine Learning models (Logistic Regression, Random Forest,
             and Support Vector Machine), compares their performance, saves evaluation plots,
             and exports the best-performing model as a serialized joblib pipeline.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set matplotlib backend to 'Agg' to avoid GUI popups during automated execution
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

# ---------------------------------------------------------
# 1. SETUP AND LOAD DATA
# ---------------------------------------------------------
print("="*60)
print("  CODEALPHA DISEASE PREDICTION MODEL TRAINING & EVALUATION  ")
print("="*60)

# Create necessary directories if they don't exist
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

# Load the dataset
data_path = os.path.join("data", "heart.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please extract archive.zip first.")

print(f"[*] Loading dataset from: {data_path}")
df = pd.read_csv(data_path)
print(f"[*] Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

# Split features (X) and target (y)
# The column 'target' indicates the presence of heart disease (1 = yes, 0 = no)
X = df.drop(columns=["target"])
y = df["target"]

# ---------------------------------------------------------
# 2. DEFINE PREPROCESSING PIPELINE
# ---------------------------------------------------------
# Categorical columns:
# - sex: 1 = male, 0 = female
# - cp: chest pain type (0, 1, 2, 3)
# - fbs: fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
# - restecg: resting electrocardiographic results (0, 1, 2)
# - exang: exercise induced angina (1 = yes, 0 = no)
# - slope: the slope of the peak exercise ST segment (0, 1, 2)
# - ca: number of major vessels (0-4) colored by flourosopy
# - thal: thalassemia (0 = null, 1 = normal, 2 = fixed defect, 3 = reversible defect)
categorical_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

# Numerical columns:
# - age: age in years
# - trestbps: resting blood pressure (in mm Hg on admission to the hospital)
# - chol: serum cholesterol in mg/dl
# - thalach: maximum heart rate achieved
# - oldpeak: ST depression induced by exercise relative to rest
numerical_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]

print("[*] Setting up data preprocessing pipeline...")
# Numeric transformer: impute missing with median, then scale
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical transformer: impute missing with mode, then one-hot encode
# handle_unknown='ignore' allows the pipeline to gracefully handle unseen categories during inference
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

# Combine into a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ---------------------------------------------------------
# 3. SPLIT DATA INTO TRAIN AND TEST SETS
# ---------------------------------------------------------
# Using stratify=y to ensure both classes are equally represented in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"[*] Train set shape: {X_train.shape[0]} samples")
print(f"[*] Test set shape: {X_test.shape[0]} samples")

# ---------------------------------------------------------
# 4. TRAIN AND COMPARE THREE MODELS
# ---------------------------------------------------------
# Define the models and their hyperparameter grids for tuning
models_config = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000, random_state=42, solver="liblinear"),
        "params": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__penalty": ["l1", "l2"]
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [None, 5, 10, 15],
            "classifier__min_samples_split": [2, 5, 10]
        }
    },
    "Support Vector Machine": {
        "model": SVC(probability=True, random_state=42),
        "params": {
            "classifier__C": [0.1, 1, 10],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__gamma": ["scale", "auto", 0.1]
        }
    }
}

# Dictionary to store performance results
results = {}
best_estimators = {}

for model_name, config in models_config.items():
    print(f"\n[+] Training and tuning {model_name}...")
    
    # Create a pipeline combining preprocessing and the model
    clf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", config["model"])
    ])
    
    # Setup Grid Search CV
    grid_search = GridSearchCV(
        clf_pipeline,
        param_grid=config["params"],
        cv=5,
        scoring="f1",  # F1 is balanced and appropriate for classification
        n_jobs=-1
    )
    
    # Fit the grid search
    grid_search.fit(X_train, y_train)
    print(f"    - Best hyperparameters: {grid_search.best_params_}")
    
    # Make predictions on test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Compute metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"    - Metrics: Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1-Score={f1:.4f}, ROC-AUC={auc:.4f}")
    
    # Store results
    results[model_name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc,
        "confusion_matrix": cm,
        "y_proba": y_proba,
        "y_pred": y_pred
    }
    best_estimators[model_name] = best_model

# ---------------------------------------------------------
# 5. GENERATE AND SAVE EVALUATION PLOTS
# ---------------------------------------------------------
print("\n[*] Generating evaluation plots...")
sns.set_theme(style="whitegrid")

# Plot 1: Model Metrics Comparison Bar Chart
metrics_df = pd.DataFrame(results).T.drop(columns=["confusion_matrix", "y_proba", "y_pred"])
metrics_df_melted = metrics_df.reset_index().melt(id_vars="index", var_name="Metric", value_name="Score")
metrics_df_melted.rename(columns={"index": "Model"}, inplace=True)

plt.figure(figsize=(10, 6))
sns.barplot(data=metrics_df_melted, x="Metric", y="Score", hue="Model", palette="muted")
plt.title("Model Performance Comparison", fontsize=15, fontweight="bold", pad=15)
plt.ylim(0.7, 1.05)
plt.ylabel("Score")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join("images", "model_comparison.png"), dpi=150)
plt.close()
print("    - Saved model comparison plot to 'images/model_comparison.png'")

# Plot 2: ROC Curves
plt.figure(figsize=(8, 6))
for model_name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_test, metrics["y_proba"])
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {metrics['ROC-AUC']:.3f})", lw=2)

plt.plot([0, 1], [0, 1], color="darkgrey", linestyle="--", lw=1)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight="bold", pad=12)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join("images", "roc_curves.png"), dpi=150)
plt.close()
print("    - Saved ROC curves plot to 'images/roc_curves.png'")

# Plot 3: Confusion Matrices Subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (model_name, metrics) in enumerate(results.items()):
    ax = axes[idx]
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                annot_kws={"size": 14, "weight": "bold"}, ax=ax)
    ax.set_title(f"{model_name}\nConfusion Matrix", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticklabels(["No Disease", "Disease"])
    ax.set_yticklabels(["No Disease", "Disease"])

plt.tight_layout()
plt.savefig(os.path.join("images", "confusion_matrices.png"), dpi=150)
plt.close()
print("    - Saved confusion matrices plot to 'images/confusion_matrices.png'")

# ---------------------------------------------------------
# 6. MODEL SELECTION AND SAVE THE BEST PIPELINE
# ---------------------------------------------------------
print("\n[*] Comparing models to select the best performer...")
# Determine the best model using F1-score as the primary metric
best_model_name = max(results, key=lambda k: results[k]["F1-Score"])
best_pipeline = best_estimators[best_model_name]

print(f"\n" + "="*50)
print(f" WINNER: {best_model_name} with F1-Score of {results[best_model_name]['F1-Score']:.4f}!")
print("="*50)

# Export the entire best pipeline (preprocessor + model)
model_save_path = os.path.join("models", "disease_model.pkl")
joblib.dump(best_pipeline, model_save_path)
print(f"[*] Saved the final trained model pipeline to: {model_save_path}")
print("Training and evaluation process complete!")
print("="*60)
