import os
import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from data_preprocessing import (
    load_data, clean_data, engineer_features, 
    get_preprocessor, preprocess_and_split
)
from model_training import (
    train_and_tune_model, evaluate_model, 
    plot_confusion_matrix, plot_roc_curves, plot_feature_importances
)

def run_training_pipeline():
    print("=" * 60)
    print("           STARTING CREDIT SCORING TRAINING PIPELINE")
    print("=" * 60)
    
    # 1. Load Data
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'german_credit_data.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please extract data/german_credit_data.csv first.")
        
    print(f"Loading data from: {data_path}")
    raw_df = load_data(data_path)
    
    # 2. Clean and Engineer Features
    print("Cleaning and engineering features...")
    cleaned_df = clean_data(raw_df)
    processed_df = engineer_features(cleaned_df)
    
    # Define features lists
    categorical_cols = [
        'status_account', 'credit_history', 'purpose', 'status_savings', 
        'years_employment', 'status_and_sex', 'secondary_obligor', 
        'collateral', 'other_installment_plans', 'housing', 'job', 
        'telephone', 'is_foreign_worker'
    ]
    
    numerical_cols = [
        'month_duration', 'log_credit_amount', 'payment_to_income_ratio', 
        'residence_since', 'age', 'n_credits', 'n_guarantors', 
        'credit_amount_per_month'
    ]
    
    # 3. Preprocess and Split
    print("Splitting dataset into train (80%) and test (20%)...")
    X_train, X_test, y_train, y_test = preprocess_and_split(
        processed_df, target_col='target', test_size=0.2, random_state=42
    )
    print(f"Train set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    # Setup Preprocessor ColumnTransformer
    preprocessor = get_preprocessor(categorical_cols, numerical_cols)
    
    # 4. Model Setup & Grid Search Tuning
    
    # Model 1: Logistic Regression
    print("\n--- Tuning Logistic Regression ---")
    lr_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
    ])
    lr_params = {
        'classifier__C': [0.01, 0.1, 1.0, 10.0],
        'classifier__solver': ['lbfgs', 'liblinear']
    }
    best_lr, best_lr_params = train_and_tune_model(lr_pipeline, X_train, y_train, lr_params, cv=5, scoring='roc_auc')
    
    # Model 2: Decision Tree Classifier
    print("\n--- Tuning Decision Tree Classifier ---")
    dt_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(class_weight='balanced', random_state=42))
    ])
    dt_params = {
        'classifier__max_depth': [3, 5, 8, 12, None],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
    best_dt, best_dt_params = train_and_tune_model(dt_pipeline, X_train, y_train, dt_params, cv=5, scoring='roc_auc')
    
    # Model 3: Random Forest Classifier
    print("\n--- Tuning Random Forest Classifier ---")
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])
    rf_params = {
        'classifier__n_estimators': [50, 100, 200],
        'classifier__max_depth': [5, 10, 15, None],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
    best_rf, best_rf_params = train_and_tune_model(rf_pipeline, X_train, y_train, rf_params, cv=5, scoring='roc_auc')
    
    # 5. Evaluate and Compare on Test Set
    print("\nEvaluating all tuned models on the test set...")
    lr_metrics = evaluate_model(best_lr, X_test, y_test)
    dt_metrics = evaluate_model(best_dt, X_test, y_test)
    rf_metrics = evaluate_model(best_rf, X_test, y_test)
    
    results = {
        'Logistic Regression': lr_metrics,
        'Decision Tree': dt_metrics,
        'Random Forest': rf_metrics
    }
    
    # Print results summary table
    summary_data = []
    for model_name, metrics in results.items():
        summary_data.append({
            'Model': model_name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1-Score': f"{metrics['f1']:.4f}",
            'ROC-AUC': f"{metrics['roc_auc']:.4f}"
        })
    summary_df = pd.DataFrame(summary_data)
    print("\n" + "=" * 65)
    print("                    MODEL PERFORMANCE COMPARISON")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print("=" * 65)
    
    # 6. Save Plots
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports', 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    print("\nSaving Confusion Matrices...")
    plot_confusion_matrix(lr_metrics['confusion_matrix'], 'Logistic Regression', 
                          os.path.join(figures_dir, 'confusion_matrix_logistic_regression.png'))
    plot_confusion_matrix(dt_metrics['confusion_matrix'], 'Decision Tree', 
                          os.path.join(figures_dir, 'confusion_matrix_decision_tree.png'))
    plot_confusion_matrix(rf_metrics['confusion_matrix'], 'Random Forest', 
                          os.path.join(figures_dir, 'confusion_matrix_random_forest.png'))
    
    print("Saving combined ROC Curves...")
    models_dict = {
        'Logistic Regression': best_lr,
        'Decision Tree': best_dt,
        'Random Forest': best_rf
    }
    plot_roc_curves(models_dict, X_test, y_test, os.path.join(figures_dir, 'roc_curve_comparison.png'))
    
    # Save Feature Importance Plot for Random Forest
    print("Saving Feature Importance Plot...")
    # Get feature names from preprocessor
    ohe_cols = best_rf.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(categorical_cols).tolist()
    feature_names = numerical_cols + ohe_cols
    rf_importances = best_rf.named_steps['classifier'].feature_importances_
    plot_feature_importances(rf_importances, feature_names, 'Random Forest Classifier', top_n=15,
                             save_path=os.path.join(figures_dir, 'feature_importances_random_forest.png'))
    
    # 7. Select and Save Best Model
    # We will select the model with the highest ROC-AUC on the test set
    best_model_name = max(results, key=lambda k: results[k]['roc_auc'])
    best_model_pipeline = models_dict[best_model_name]
    
    print(f"\nSelected Best Model: {best_model_name} (ROC-AUC = {results[best_model_name]['roc_auc']:.4f})")
    
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, 'best_model.joblib')
    
    joblib.dump(best_model_pipeline, model_save_path)
    print(f"Best model pipeline saved to: {model_save_path}")
    print("=" * 60)
    
if __name__ == "__main__":
    run_pipeline_dir = os.path.dirname(__file__)
    # Add src to python path if run directly
    import sys
    sys.path.append(run_pipeline_dir)
    run_training_pipeline()
