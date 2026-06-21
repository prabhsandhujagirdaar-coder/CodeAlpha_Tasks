import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# Set high-quality plotting style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

def train_and_tune_model(pipeline, X_train, y_train, param_grid, cv=5, scoring='f1'):
    """
    Performs grid search cross-validation on a pipeline and returns the best tuned pipeline.
    """
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV Score ({scoring}): {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_, grid_search.best_params_

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model on test data and returns a dictionary of metrics.
    """
    y_pred = model.predict(X_test)
    
    # Check if the model has predict_proba
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        y_prob = None
        roc_auc = None
        
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc,
        'confusion_matrix': cm
    }
    
    return metrics

def plot_confusion_matrix(cm, model_name, save_path=None):
    """
    Plots the confusion matrix as a Seaborn heatmap and saves it if save_path is provided.
    """
    plt.figure(figsize=(6, 5))
    
    # Custom color palette matching premium dark-blue vibe
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=['Bad Credit (0)', 'Good Credit (1)'],
        yticklabels=['Bad Credit (0)', 'Good Credit (1)'],
        annot_kws={"size": 14, "weight": "bold"}
    )
    
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, pad=15)
    plt.ylabel('Actual Category', fontsize=12)
    plt.xlabel('Predicted Category', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion Matrix saved to {save_path}")
    plt.close()

def plot_roc_curves(models_dict, X_test, y_test, save_path=None):
    """
    Plots ROC curves for all models in models_dict on the same chart.
    """
    plt.figure(figsize=(8, 7))
    
    # Diagonal line (random guessing)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guessing (AUC = 0.50)')
    
    # Color palette
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = roc_auc_score(y_test, y_prob)
            plt.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, 
                     label=f'{name} (AUC = {auc_val:.3f})')
        else:
            print(f"Model {name} does not support probability predictions; skipped in ROC plot.")
            
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve Comparison', fontsize=14, pad=15)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC Curve saved to {save_path}")
    plt.close()

def plot_feature_importances(feature_importances, feature_names, model_name, top_n=10, save_path=None):
    """
    Plots horizontal bar chart of feature importances.
    """
    # Sort and slice top N
    indices = np.argsort(feature_importances)[::-1]
    sorted_importances = feature_importances[indices][:top_n]
    sorted_names = np.array(feature_names)[indices][:top_n]
    
    plt.figure(figsize=(10, 6))
    
    # Create gradient of blues for visual premium feel
    colors = sns.color_palette("Blues_r", n_colors=top_n)
    
    sns.barplot(x=sorted_importances, y=sorted_names, palette=colors, hue=sorted_names, legend=False)
    
    plt.title(f'Top {top_n} Feature Importances - {model_name}', fontsize=14, pad=15)
    plt.xlabel('Relative Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature Importances saved to {save_path}")
    plt.close()
