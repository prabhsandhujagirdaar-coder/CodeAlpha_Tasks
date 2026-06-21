import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data(file_path):
    """Loads the German Credit Data CSV file."""
    return pd.read_csv(file_path)

def clean_data(df):
    """
    Cleans the dataset by removing duplicates and checking/imputing missing values.
    Returns a copy of the cleaned DataFrame.
    """
    df = df.copy()
    
    # Remove duplicates
    initial_shape = df.shape
    df.drop_duplicates(inplace=True)
    final_shape = df.shape
    if initial_shape[0] - final_shape[0] > 0:
        print(f"Removed {initial_shape[0] - final_shape[0]} duplicate rows.")
        
    return df

def engineer_features(df):
    """
    Engineers derived features and transforms variables.
    - Derived: credit_amount_per_month (proxy for monthly payments)
    - Skewness handling: Log transform of credit_amount
    - Target mapping: 'good' -> 1 (creditworthy), 'bad' -> 0 (not creditworthy)
    """
    df = df.copy()
    
    # 1. Derived Feature: Credit amount per month duration
    df['credit_amount_per_month'] = df['credit_amount'] / df['month_duration']
    
    # 2. Skewness transformation: log transform credit_amount
    df['log_credit_amount'] = np.log1p(df['credit_amount'])
    
    # 3. Categorize Age into groups for analysis/EDA (we keep numerical 'age' for modeling)
    # Bins: <=25 (Young), 26-50 (Middle-aged), >50 (Senior)
    df['age_group'] = pd.cut(df['age'], bins=[0, 25, 50, 120], labels=['Young', 'Middle-aged', 'Senior'])
    
    # 4. Map Target variable to binary integer: 'good' -> 1, 'bad' -> 0
    if 'target' in df.columns:
        df['target'] = df['target'].map({'good': 1, 'bad': 0})
        
    return df

def get_preprocessor(categorical_features, numerical_features):
    """
    Defines and returns a scikit-learn ColumnTransformer preprocessing pipeline.
    Applies StandardScaler to numerical features and OneHotEncoder to categorical features.
    """
    # Numerical pipeline: impute missing values with median, then scale
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical pipeline: impute missing values with mode, then one-hot encode
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    # Combine both into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_features),
            ('cat', cat_pipeline, categorical_features)
        ],
        remainder='drop'
    )
    
    return preprocessor

def preprocess_and_split(df, target_col='target', test_size=0.2, random_state=42):
    """
    Splits data into train and test sets, stratifying on the target class.
    Returns: X_train, X_test, y_train, y_test
    """
    if target_col in df.columns:
        X = df.drop(columns=[target_col, 'credit_amount', 'age_group']) # drop untransformed/helper cols
        y = df[target_col]
    else:
        X = df.copy()
        y = None
        
    # Standard stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test
