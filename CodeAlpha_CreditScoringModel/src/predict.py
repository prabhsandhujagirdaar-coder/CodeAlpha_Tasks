import os
import joblib
import pandas as pd
import numpy as np

# Default file paths
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best_model.joblib')

def load_prediction_pipeline(model_path=DEFAULT_MODEL_PATH):
    """Loads the trained machine learning pipeline from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Please run training first.")
    return joblib.load(model_path)

def preprocess_input(input_dict):
    """
    Converts a dictionary of raw customer details into the format expected by the model pipeline,
    engineering derived features like log_credit_amount and credit_amount_per_month.
    """
    # Create DataFrame from single row dictionary
    df = pd.DataFrame([input_dict])
    
    # Calculate derived features
    df['credit_amount_per_month'] = df['credit_amount'] / df['month_duration']
    df['log_credit_amount'] = np.log1p(df['credit_amount'])
    
    # Drop columns that are not used in X during training
    # (credit_amount is replaced by log_credit_amount; age_group is only for EDA)
    cols_to_drop = [c for c in ['credit_amount', 'age_group', 'target'] if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    
    return df

def predict_creditworthiness(input_data, model_path=DEFAULT_MODEL_PATH):
    """
    Predicts creditworthiness of an applicant.
    input_data: dict of raw feature values.
    Returns: dict with prediction ('good'/'bad') and risk probabilities.
    """
    pipeline = load_prediction_pipeline(model_path)
    X_processed = preprocess_input(input_data)
    
    # Predict class (1 = good, 0 = bad)
    pred_class = pipeline.predict(X_processed)[0]
    probabilities = pipeline.predict_proba(X_processed)[0]
    
    creditworthiness = "good" if pred_class == 1 else "bad"
    prob_good = probabilities[1]
    prob_bad = probabilities[0]
    
    return {
        'prediction': creditworthiness,
        'probability_good': prob_good,
        'probability_bad': prob_bad
    }

# Mock profiles for easy CLI testing
TEMPLATES = {
    "1": {
        "name": "Low-Risk Applicant (High income/savings, good credit history)",
        "data": {
            "status_account": "no checking account",
            "month_duration": 12,
            "credit_history": "existing credits paid back duly till now",
            "purpose": "car (new)",
            "credit_amount": 1500,
            "status_savings": ">= 1000 DM",
            "years_employment": ">= 7 years",
            "payment_to_income_ratio": 2,
            "status_and_sex": "male : single",
            "secondary_obligor": "none",
            "residence_since": 4,
            "collateral": "real estate",
            "age": 45,
            "other_installment_plans": "none",
            "housing": "own",
            "n_credits": 1,
            "job": "skilled employee/ official",
            "n_guarantors": 1,
            "telephone": "yes, registered under the customers name",
            "is_foreign_worker": "yes"
        }
    },
    "2": {
        "name": "High-Risk Applicant (Overdrawn, short employment, large loan amount)",
        "data": {
            "status_account": "< 0 DM",
            "month_duration": 48,
            "credit_history": "no credits taken/ all credits paid back duly", # counter-intuitively, no history or all paid back at other banks can represent risk
            "purpose": "car (new)",
            "credit_amount": 12000,
            "status_savings": "< 100 DM",
            "years_employment": "< 1 year",
            "payment_to_income_ratio": 4,
            "status_and_sex": "female : divorced/separated/married",
            "secondary_obligor": "none",
            "residence_since": 1,
            "collateral": "none",
            "age": 22,
            "other_installment_plans": "bank",
            "housing": "rent",
            "n_credits": 2,
            "job": "unskilled - resident",
            "n_guarantors": 1,
            "telephone": "none",
            "is_foreign_worker": "yes"
        }
    }
}

def interactive_cli():
    print("=" * 60)
    print("      CREDIT SCORING MODEL - INTERACTIVE PREDICTION TOOL")
    print("=" * 60)
    print("Select an option:")
    print("1. Test with Low-Risk Profile Template")
    print("2. Test with High-Risk Profile Template")
    print("3. Enter Custom Applicant Details")
    print("=" * 60)
    
    choice = input("Enter choice (1, 2, or 3): ").strip()
    
    if choice in ["1", "2"]:
        selected = TEMPLATES[choice]
        print(f"\nRunning prediction for: {selected['name']}...")
        run_prediction(selected['data'])
    elif choice == "3":
        print("\nPlease enter details for the applicant (leave blank for defaults):")
        custom_data = get_custom_input()
        run_prediction(custom_data)
    else:
        print("Invalid choice. Exiting.")

def get_custom_input():
    # Prompt user for main items, default to template 1 values if blank
    default = TEMPLATES["1"]["data"]
    
    def prompt(msg, key, val_type=str):
        user_in = input(f"{msg} [Default: {default[key]}]: ").strip()
        if user_in == "":
            return default[key]
        try:
            return val_type(user_in)
        except ValueError:
            print(f"Invalid input type, using default: {default[key]}")
            return default[key]
            
    data = {}
    print("\n--- Categorical Fields ---")
    data["status_account"] = prompt(
        "Checking account status (< 0 DM, 0 to < 200 DM, >= 200 DM, no checking account)", 
        "status_account"
    )
    data["credit_history"] = prompt(
        "Credit history status (critical account, existing credits paid duly, delay in past, etc.)", 
        "credit_history"
    )
    data["purpose"] = prompt(
        "Purpose of loan (car (new), car (used), radio/television, education, furniture/equipment, etc.)", 
        "purpose"
    )
    data["status_savings"] = prompt(
        "Savings status (< 100 DM, 100 to < 500 DM, 500 to < 1000 DM, >= 1000 DM, unknown/ no savings account)", 
        "status_savings"
    )
    data["years_employment"] = prompt(
        "Employment length (< 1 year, 1 to < 4 years, 4 to < 7 years, >= 7 years, unemployed)", 
        "years_employment"
    )
    data["status_and_sex"] = prompt(
        "Personal status and sex (male : single, female : divorced/separated/married, etc.)", 
        "status_and_sex"
    )
    data["housing"] = prompt(
        "Housing situation (own, rent, for free)", 
        "housing"
    )
    data["job"] = prompt(
        "Job qualification level (skilled employee/ official, unskilled - resident, management, etc.)", 
        "job"
    )
    data["is_foreign_worker"] = prompt(
        "Is foreign worker? (yes, no)", 
        "is_foreign_worker"
    )
    
    print("\n--- Numerical Fields ---")
    data["month_duration"] = prompt("Loan duration in months", "month_duration", int)
    data["credit_amount"] = prompt("Credit amount (in DM)", "credit_amount", int)
    data["payment_to_income_ratio"] = prompt("Installment rate as % of disposable income (1-4)", "payment_to_income_ratio", int)
    data["residence_since"] = prompt("Duration at present residence (years)", "residence_since", int)
    data["age"] = prompt("Applicant age (years)", "age", int)
    data["n_credits"] = prompt("Number of existing credits at this bank", "n_credits", int)
    data["n_guarantors"] = prompt("Number of people liable to provide maintenance", "n_guarantors", int)
    
    # Fill remaining columns with defaults
    for k, v in default.items():
        if k not in data:
            data[k] = v
            
    return data

def run_prediction(data):
    try:
        result = predict_creditworthiness(data)
        print("\n" + "=" * 45)
        print("                 PREDICTION RESULT")
        print("=" * 45)
        print(f"Applicant Classification:  {result['prediction'].upper()}")
        print("-" * 45)
        print(f"Probability - CREDITWORTHY (Good):  {result['probability_good'] * 100:.2f}%")
        print(f"Probability - RISK (Bad):           {result['probability_bad'] * 100:.2f}%")
        print("=" * 45)
        
        if result['prediction'] == "good":
            print("Decision Recommendation: APPROVE CREDIT APPLICATION")
        else:
            print("Decision Recommendation: REJECT OR REQUEST COLLATERAL")
        print("=" * 45 + "\n")
    except Exception as e:
        print(f"\nError during prediction: {e}")
        print("Make sure you have trained the model and saved it in the 'models/' folder.\n")

if __name__ == "__main__":
    interactive_cli()
