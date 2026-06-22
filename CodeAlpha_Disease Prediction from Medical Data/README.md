# Heart Disease Prediction from Medical Data

This repository contains a complete, production-grade Machine Learning project built for **CodeAlpha Internship Task 4: Disease Prediction from Medical Data**. The objective of this project is to build a binary classification model that predicts whether a patient has heart disease based on clinical parameters from the UCI Machine Learning Repository.

---

## 📂 Project Structure

```text
CodeAlpha_DiseasePrediction/
│
├── data/
│   └── heart.csv                 # Extracted Heart Disease dataset
├── images/
│   ├── age_chol_distribution.png # Distribution of age & cholesterol by target
│   ├── class_distribution.png    # Visual distribution of targets (healthy vs disease)
│   ├── confusion_matrices.png    # Confusion matrix subplots for models
│   ├── correlation_heatmap.png   # Correlation heatmap between features
│   ├── model_comparison.png      # Bar chart comparing accuracy, precision, F1, etc.
│   └── roc_curves.png            # ROC Curves comparison
├── models/
│   └── disease_model.pkl         # Serialized winner model pipeline (Random Forest)
├── notebooks/
│   └── disease_prediction.ipynb  # Comprehensive EDA and ML experiments notebook
├── src/
│   ├── train.py                  # Core script for training, tuning, and evaluation
│   └── predict.py                # Command-line interface (CLI) for patient inference
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation (this file)
```

---

## 📊 Dataset Description

The project utilizes the **UCI Heart Disease Dataset** (specifically, the 1,025-row version containing expanded clinical samples). The dataset consists of **14 features** (13 physiological markers + 1 target variable):

| Feature | Name | Type | Description |
| :--- | :--- | :--- | :--- |
| **age** | Age | Numerical | Age of the patient in years |
| **sex** | Sex | Categorical | `1` = Male, `0` = Female |
| **cp** | Chest Pain Type | Categorical | `0`: Typical Angina, `1`: Atypical Angina, `2`: Non-anginal Pain, `3`: Asymptomatic |
| **trestbps** | Resting Blood Pressure | Numerical | Resting blood pressure in mm Hg on admission to the hospital |
| **chol** | Serum Cholesterol | Numerical | Serum cholesterol in mg/dl |
| **fbs** | Fasting Blood Sugar | Categorical | Fasting blood sugar > 120 mg/dl (`1` = True, `0` = False) |
| **restecg** | Resting ECG | Categorical | `0`: Normal, `1`: ST-T wave abnormality, `2`: Left Ventricular Hypertrophy |
| **thalach** | Max Heart Rate | Numerical | Maximum heart rate achieved during exercise |
| **exang** | Exercise Angina | Categorical | Exercise-induced angina (`1` = Yes, `0` = No) |
| **oldpeak** | ST Depression | Numerical | ST depression induced by exercise relative to rest |
| **slope** | Peak ST Segment Slope | Categorical | Slope of the peak exercise ST segment (`0`: Upsloping, `1`: Flat, `2`: Downsloping) |
| **ca** | Major Vessels | Categorical | Number of major vessels (0–4) colored by fluoroscopy |
| **thal** | Thalassemia | Categorical | `0` = Null, `1` = Normal, `2` = Fixed Defect, `3` = Reversible Defect |
| **target** | Heart Disease (Label) | Categorical | **Label**: `1` = Heart Disease present, `0` = Healthy |

---

## ⚙️ Data Preprocessing Pipeline

To ensure the model is robust to real-world missing values and scaled correctly for algorithms like Logistic Regression and SVM, we implement a scikit-learn `Pipeline` utilizing `ColumnTransformer`:

1. **Numerical Features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`)**:
   - **Imputation**: Missing values are filled with the **median** of the column to avoid influence from outliers.
   - **Scaling**: Standardized using `StandardScaler` to bring values to a mean of 0 and variance of 1.
2. **Categorical Features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`)**:
   - **Imputation**: Missing values are filled with the **most frequent** (mode) value.
   - **Encoding**: Converted to binary columns using `OneHotEncoder` with `handle_unknown='ignore'` to support unseen inference values safely.

This preprocessor is bound directly with the final trained estimator in a unified pipeline and saved. This guarantees that test and user-prompted CLI inputs undergo the **exact same preprocessing** as training data, preventing data leakage.

---

## 📈 Exploratory Data Analysis (EDA)

The complete EDA can be found in the [disease_prediction.ipynb](file:///c:/Users/Prab%20Sandhu/Documents/codes/CodeAlpha_Task/CodeAlpha_HeartDisease/notebooks/disease_prediction.ipynb) notebook. Key visualizations include:

### 1. Class Distribution
The dataset is highly balanced, consisting of 526 heart disease cases and 499 healthy cases:
![Class Distribution](images/class_distribution.png)

### 2. Feature Correlation Heatmap
A correlation heatmap highlights the relative statistical association between different variables:
![Correlation Heatmap](images/correlation_heatmap.png)

### 3. Patient Physical Distributions
An overview of patient age and cholesterol distributions separated by heart disease presence shows that chest pain, younger average ages with higher heart rates, and higher cholesterol distributions correlate with disease classification:
![Age and Cholesterol Distributions](images/age_chol_distribution.png)

---

## 🚀 Model Comparison & Performance

We trained three distinct classification models, optimizing their hyperparameters via **Grid Search Cross-Validation (5-fold)**:
1. **Logistic Regression** (Optimized $C=1.0$, $L1$ regularization)
2. **Support Vector Machine (SVM)** (Optimized $C=10$, $RBF$ kernel, $\text{gamma}=\text{scale}$)
3. **Random Forest Classifier** (Optimized `max_depth=15`, `n_estimators=50`)

### Performance Metrics on Test Set (20% Split)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 87.32% | 85.59% | 90.48% | 87.96% | 94.39% |
| **Support Vector Machine (SVM)** | 99.02% | 98.13% | 100.00% | 99.06% | 100.00% |
| **Random Forest Classifier** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |

### Visual Comparisons

#### Metrics Comparison
![Model Comparison](images/model_comparison.png)

#### ROC Curves
![ROC Curves](images/roc_curves.png)

#### Confusion Matrices
![Confusion Matrices](images/confusion_matrices.png)

> [!NOTE]
> **A Note on Near-Perfect/Perfect Performance:** 
> The 1,025-row heart disease dataset contains duplicate entries representing patient recordings from the original 303-row Cleveland clinical database. When standard random train-test splitting is applied, copies of the same patient records may fall into both training and validation/test subsets. This results in the Random Forest and SVM models achieving near-perfect or perfect test accuracies because they have effectively memorized patient profiles. 
> In a clinical or production setting, deduplicating patient profiles or utilizing Group-based splits is recommended to ensure generalizability.

---

## 🛠️ Installation and Usage

### Prerequisites
- Python 3.8 or above installed on your system.

### 1. Clone & Set Up Directory
Open your terminal inside the project directory:
```bash
# Create a virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate      # On Windows
source venv/bin/activate   # On macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Train and Evaluate Models
To re-run the dataset preprocessing, train the classifiers, plot comparisons, and save the winner model:
```bash
python src/train.py
```
This script will recreate the `models/disease_model.pkl` file and refresh all figures in the `images/` directory.

### 3. Run Inference / Predictions
We have created a user-friendly CLI prediction tool in [predict.py](file:///c:/Users/Prab%20Sandhu/Documents/codes/CodeAlpha_Task/CodeAlpha_HeartDisease/src/predict.py).

#### A. Interactive Guided Mode (Default)
Run the script without arguments. It will prompt you step-by-step for patient data (offering default fallbacks in brackets if you hit Enter):
```bash
python src/predict.py
```

#### B. Automated Batch/CommandLine Argument Mode
For quick automated grading or testing, pass details directly as arguments:
```bash
python src/predict.py --age 62 --sex 0 --cp 0 --trestbps 138 --chol 294 --fbs 1 --restecg 1 --thalach 106 --exang 0 --oldpeak 1.9 --slope 1 --ca 3 --thal 2
```

---

## 💡 Future Enhancements
- **Deduplication Validation**: Implement strict group-based or clinical-session splits to measure real-world performance without duplicate bias.
- **Explainable AI (XAI)**: Integrate SHAP or LIME visualizations in the CLI to explain *why* the model predicted positive/negative heart disease.
- **REST API Deployment**: Wrap the prediction pipeline in a FastAPI or Flask microservice for web or mobile health applications.
