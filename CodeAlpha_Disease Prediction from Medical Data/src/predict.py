"""
src/predict.py
Author: CodeAlpha Intern
Description: Command-line script to perform inference with the trained Heart Disease
             Prediction model. Supports both an interactive step-by-step console
             guide and raw command-line arguments for batch or automated predictions.
"""

import os
import sys
import argparse
import joblib
import pandas as pd
import numpy as np

# Define columns expected by the training pipeline
FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

# Define default values for a patient to help guide inputs
DEFAULTS = {
    "age": 54,
    "sex": 1,        # Male
    "cp": 0,         # Typical angina
    "trestbps": 130, # mm Hg
    "chol": 240,     # mg/dl
    "fbs": 0,        # sugar <= 120 mg/dl
    "restecg": 1,    # ST-T wave abnormality
    "thalach": 150,  # Max heart rate
    "exang": 0,      # No exercise angina
    "oldpeak": 1.0,  # ST depression
    "slope": 1,      # Flat
    "ca": 0,         # 0 vessels colored
    "thal": 2        # Fixed defect
}

def load_model():
    """Loads the trained model pipeline from models/disease_model.pkl"""
    model_path = os.path.join("models", "disease_model.pkl")
    if not os.path.exists(model_path):
        print(f"Error: Model not found at '{model_path}'. Please run 'python src/train.py' first.")
        sys.exit(1)
    
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        print(f"Error loading the model: {e}")
        sys.exit(1)

def get_interactive_input():
    """Prompts the user step-by-step to enter patient details in the console"""
    print("\n" + "="*50)
    print("      PATIENT MEDICAL DETAILS INPUT GUIDE      ")
    print("="*50)
    print("Press Enter to use the default value shown in [brackets].\n")
    
    patient_data = {}
    
    # 1. Age
    while True:
        val = input(f"Age (1 - 120) [{DEFAULTS['age']}]: ").strip()
        if not val:
            patient_data["age"] = DEFAULTS["age"]
            break
        try:
            age = int(val)
            if 1 <= age <= 120:
                patient_data["age"] = age
                break
            print("Please enter an age between 1 and 120.")
        except ValueError:
            print("Invalid input. Please enter an integer.")
            
    # 2. Sex
    while True:
        val = input(f"Sex (1 = Male, 0 = Female) [{DEFAULTS['sex']}]: ").strip()
        if not val:
            patient_data["sex"] = DEFAULTS["sex"]
            break
        if val in ["0", "1"]:
            patient_data["sex"] = int(val)
            break
        print("Please enter 0 or 1.")

    # 3. Chest Pain Type (cp)
    print("\nChest Pain Type (cp):")
    print("  0: Typical Angina")
    print("  1: Atypical Angina")
    print("  2: Non-anginal Pain")
    print("  3: Asymptomatic")
    while True:
        val = input(f"Selection (0-3) [{DEFAULTS['cp']}]: ").strip()
        if not val:
            patient_data["cp"] = DEFAULTS["cp"]
            break
        if val in ["0", "1", "2", "3"]:
            patient_data["cp"] = int(val)
            break
        print("Please enter a value between 0 and 3.")

    # 4. Resting Blood Pressure (trestbps)
    while True:
        val = input(f"\nResting Blood Pressure in mm Hg (50 - 250) [{DEFAULTS['trestbps']}]: ").strip()
        if not val:
            patient_data["trestbps"] = DEFAULTS["trestbps"]
            break
        try:
            bps = int(val)
            if 50 <= bps <= 250:
                patient_data["trestbps"] = bps
                break
            print("Please enter a blood pressure between 50 and 250.")
        except ValueError:
            print("Invalid input. Please enter an integer.")

    # 5. Serum Cholesterol (chol)
    while True:
        val = input(f"Serum Cholesterol in mg/dl (100 - 600) [{DEFAULTS['chol']}]: ").strip()
        if not val:
            patient_data["chol"] = DEFAULTS["chol"]
            break
        try:
            chol = int(val)
            if 100 <= chol <= 600:
                patient_data["chol"] = chol
                break
            print("Please enter a cholesterol value between 100 and 600.")
        except ValueError:
            print("Invalid input. Please enter an integer.")

    # 6. Fasting Blood Sugar (fbs)
    while True:
        val = input(f"Fasting Blood Sugar > 120 mg/dl (1 = Yes, 0 = No) [{DEFAULTS['fbs']}]: ").strip()
        if not val:
            patient_data["fbs"] = DEFAULTS["fbs"]
            break
        if val in ["0", "1"]:
            patient_data["fbs"] = int(val)
            break
        print("Please enter 0 or 1.")

    # 7. Resting Electrocardiographic Results (restecg)
    print("\nResting ECG results:")
    print("  0: Normal")
    print("  1: ST-T wave abnormality (T wave inversions and/or ST elevation or depression)")
    print("  2: Showing probable or definite left ventricular hypertrophy")
    while True:
        val = input(f"Selection (0-2) [{DEFAULTS['restecg']}]: ").strip()
        if not val:
            patient_data["restecg"] = DEFAULTS["restecg"]
            break
        if val in ["0", "1", "2"]:
            patient_data["restecg"] = int(val)
            break
        print("Please enter a value between 0 and 2.")

    # 8. Maximum Heart Rate Achieved (thalach)
    while True:
        val = input(f"\nMaximum Heart Rate Achieved (50 - 220) [{DEFAULTS['thalach']}]: ").strip()
        if not val:
            patient_data["thalach"] = DEFAULTS["thalach"]
            break
        try:
            hr = int(val)
            if 50 <= hr <= 220:
                patient_data["thalach"] = hr
                break
            print("Please enter a heart rate between 50 and 220.")
        except ValueError:
            print("Invalid input. Please enter an integer.")

    # 9. Exercise Induced Angina (exang)
    while True:
        val = input(f"Exercise Induced Angina (1 = Yes, 0 = No) [{DEFAULTS['exang']}]: ").strip()
        if not val:
            patient_data["exang"] = DEFAULTS["exang"]
            break
        if val in ["0", "1"]:
            patient_data["exang"] = int(val)
            break
        print("Please enter 0 or 1.")

    # 10. ST Depression (oldpeak)
    while True:
        val = input(f"ST Depression relative to rest (0.0 - 10.0) [{DEFAULTS['oldpeak']}]: ").strip()
        if not val:
            patient_data["oldpeak"] = DEFAULTS["oldpeak"]
            break
        try:
            op = float(val)
            if 0.0 <= op <= 10.0:
                patient_data["oldpeak"] = op
                break
            print("Please enter a decimal value between 0.0 and 10.0.")
        except ValueError:
            print("Invalid input. Please enter a floating point number.")

    # 11. Slope of peak exercise ST segment (slope)
    print("\nSlope of the peak exercise ST segment:")
    print("  0: Upsloping")
    print("  1: Flat")
    print("  2: Downsloping")
    while True:
        val = input(f"Selection (0-2) [{DEFAULTS['slope']}]: ").strip()
        if not val:
            patient_data["slope"] = DEFAULTS["slope"]
            break
        if val in ["0", "1", "2"]:
            patient_data["slope"] = int(val)
            break
        print("Please enter a value between 0 and 2.")

    # 12. Number of major vessels colored by fluoroscopy (ca)
    while True:
        val = input(f"\nNumber of major vessels (0-4) colored by fluoroscopy [{DEFAULTS['ca']}]: ").strip()
        if not val:
            patient_data["ca"] = DEFAULTS["ca"]
            break
        if val in ["0", "1", "2", "3", "4"]:
            patient_data["ca"] = int(val)
            break
        print("Please enter an integer between 0 and 4.")

    # 13. Thalassemia (thal)
    print("\nThalassemia status:")
    print("  0: Null / Normal")
    print("  1: Normal")
    print("  2: Fixed Defect")
    print("  3: Reversible Defect")
    while True:
        val = input(f"Selection (0-3) [{DEFAULTS['thal']}]: ").strip()
        if not val:
            patient_data["thal"] = DEFAULTS["thal"]
            break
        if val in ["0", "1", "2", "3"]:
            patient_data["thal"] = int(val)
            break
        print("Please enter a value between 0 and 3.")

    return patient_data

def main():
    # Set up command-line arguments (for script-based/automated batch usage)
    parser = argparse.ArgumentParser(description="Predict heart disease probability from patient medical records.")
    parser.add_argument("--age", type=int, help="Age in years")
    parser.add_argument("--sex", type=int, choices=[0, 1], help="Sex (1=Male, 0=Female)")
    parser.add_argument("--cp", type=int, choices=[0, 1, 2, 3], help="Chest Pain Type (0-3)")
    parser.add_argument("--trestbps", type=int, help="Resting Blood Pressure in mm Hg")
    parser.add_argument("--chol", type=int, help="Serum Cholesterol in mg/dl")
    parser.add_argument("--fbs", type=int, choices=[0, 1], help="Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)")
    parser.add_argument("--restecg", type=int, choices=[0, 1, 2], help="Resting ECG results (0-2)")
    parser.add_argument("--thalach", type=int, help="Maximum Heart Rate Achieved")
    parser.add_argument("--exang", type=int, choices=[0, 1], help="Exercise Induced Angina (1=Yes, 0=No)")
    parser.add_argument("--oldpeak", type=float, help="ST depression induced by exercise relative to rest")
    parser.add_argument("--slope", type=int, choices=[0, 1, 2], help="Slope of peak exercise ST segment (0-2)")
    parser.add_argument("--ca", type=int, choices=[0, 1, 2, 3, 4], help="Number of major vessels (0-4) colored by fluoroscopy")
    parser.add_argument("--thal", type=int, choices=[0, 1, 2, 3], help="Thalassemia status (0-3)")
    parser.add_argument("--batch", action="store_true", help="Run in non-interactive batch mode (uses defaults for missing args)")

    args = parser.parse_args()

    # Determine if we should run in interactive mode
    # If no arguments are passed, we trigger interactive mode (unless --batch is explicitly requested)
    is_interactive = len(sys.argv) == 1 or (len(sys.argv) == 2 and args.batch)
    
    if is_interactive and not args.batch:
        patient_data = get_interactive_input()
    else:
        # Use CLI args; fill in defaults for any missing values
        patient_data = {}
        for col in FEATURE_COLS:
            arg_val = getattr(args, col)
            if arg_val is not None:
                patient_data[col] = arg_val
            else:
                patient_data[col] = DEFAULTS[col]

    # Convert to DataFrame
    input_df = pd.DataFrame([patient_data])

    # Reorder columns to match the training setup exactly
    input_df = input_df[FEATURE_COLS]

    # Load trained model
    model = load_model()

    # Run predictions
    pred_class = model.predict(input_df)[0]
    pred_prob = model.predict_proba(input_df)[0][1]

    # Output prediction results in a visually appealing box
    print("\n" + "="*50)
    print("            DISEASE PREDICTION REPORT             ")
    print("="*50)
    print("Patient Attributes Summary:")
    print(f"  - Age / Sex: {patient_data['age']} yrs | {'Male' if patient_data['sex'] == 1 else 'Female'}")
    print(f"  - Chest Pain: Type {patient_data['cp']} | Max Heart Rate: {patient_data['thalach']} bpm")
    print(f"  - Blood Pressure: {patient_data['trestbps']} mm Hg | Cholesterol: {patient_data['chol']} mg/dl")
    print("-" * 50)
    
    print("Prediction Outcome:")
    if pred_class == 1:
        print("  >> RESULT: [ POSITIVE ] - Heart Disease Detected Risk")
        print(f"  >> CONFIDENCE / PROBABILITY: {pred_prob * 100:.2f}%")
        print("\n  [!] RECOMMENDATION: This patient displays physiological markers ")
        print("      highly correlated with coronary heart disease. It is strongly")
        print("      advised to consult a cardiologist for further diagnostic screening.")
    else:
        print("  >> RESULT: [ NEGATIVE ] - No Significant Heart Disease Risk")
        print(f"  >> CONFIDENCE / PROBABILITY: {(1 - pred_prob) * 100:.2f}% (probability of healthy)")
        print("\n  [*] RECOMMENDATION: Physiological markers are within normal parameters.")
        print("      Maintain a healthy lifestyle, active exercise, and balanced diet.")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
