import pandas as pd
import numpy as np
from train_model import load_model
from data_loader import extract_features

def predict_eligibility(model, scaler, feature_names, student_data):
    """
    Predict certificate eligibility for a student.
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        feature_names: List of feature names
        student_data: Dictionary with student data
        
    Returns:
        Prediction (0 or 1) and probability
    """
    # Create feature DataFrame
    features_df = pd.DataFrame([student_data])
    
    # Ensure all required features are present
    for feature in feature_names:
        if feature not in features_df.columns:
            features_df[feature] = 0
    
    # Select only the features used in training
    features_df = features_df[feature_names]
    
    # Handle NaN values
    features_df = features_df.fillna(0)
    
    # Scale features
    features_scaled = scaler.transform(features_df.values)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    
    return prediction, probability

def get_user_input():
    """
    Get student data from user input.
    
    Returns:
        Dictionary with student data
    """
    print("\n=== Student Certificate Eligibility Prediction ===")
    print("Enter student attendance details:\n")
    
    try:
        name = input("Student Name: ")
        total_duration = float(input("Total Duration (minutes): "))
        session_count = int(input("Number of Sessions Attended: "))
        is_guest = input("Is Guest? (yes/no): ").lower().strip() == 'yes'
        
        # Optional fields
        join_hour_input = input("Join Hour (0-23, press Enter to skip): ")
        join_hour = int(join_hour_input) if join_hour_input else 0
        
        join_day_input = input("Join Day (0-6, where 0=Monday, press Enter to skip): ")
        join_day = int(join_day_input) if join_day_input else 0
        
        has_email_input = input("Has Email? (yes/no, press Enter to skip): ")
        has_email = has_email_input.lower().strip() == 'yes' if has_email_input else True
        
        # Calculate average duration per session
        avg_duration = total_duration / session_count if session_count > 0 else 0
        
        student_data = {
            'Total Duration (minutes)': total_duration,
            'Session Count': session_count,
            'Avg Duration per Session': avg_duration,
            'Is Guest': 1 if is_guest else 0,
            'Join Hour': join_hour,
            'Join Day': join_day,
            'Has Email': 1 if has_email else 0
        }
        
        return student_data, name
        
    except ValueError as e:
        print(f"Invalid input: {e}")
        return None, None

def predict_from_csv(model, scaler, feature_names, csv_path):
    """
    Predict eligibility for students from a CSV file.
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        feature_names: List of feature names
        csv_path: Path to CSV file with student data
        
    Returns:
        DataFrame with predictions
    """
    df = pd.read_csv(csv_path)
    
    predictions = []
    probabilities = []
    
    for _, row in df.iterrows():
        student_data = {
            'Total Duration (minutes)': row.get('Total Duration (minutes)', 0),
            'Session Count': row.get('Session Count', 1),
            'Avg Duration per Session': row.get('Total Duration (minutes)', 0) / max(row.get('Session Count', 1), 1),
            'Is Guest': 1 if row.get('Guest', 'No') == 'Yes' else 0,
            'Join Hour': row.get('Join Hour', 0),
            'Join Day': row.get('Join Day', 0),
            'Has Email': 1 if pd.notna(row.get('Email')) else 0
        }
        
        pred, prob = predict_eligibility(model, scaler, feature_names, student_data)
        predictions.append(pred)
        probabilities.append(prob[1])  # Probability of being eligible
    
    df['Predicted_Eligible'] = predictions
    df['Eligibility_Probability'] = probabilities
    
    return df

def interactive_prediction():
    """
    Interactive prediction mode for single student.
    """
    try:
        # Load model
        print("Loading trained model...")
        model, scaler, feature_names = load_model()
        print("Model loaded successfully!")
        
        while True:
            student_data, name = get_user_input()
            
            if student_data is None:
                print("Please try again with valid inputs.")
                continue
            
            # Make prediction
            prediction, probability = predict_eligibility(model, scaler, feature_names, student_data)
            
            # Display results
            print(f"\n=== Prediction Results for {name} ===")
            print(f"Total Duration: {student_data['Total Duration (minutes)']} minutes")
            print(f"Sessions Attended: {student_data['Session Count']}")
            print(f"Average Duration per Session: {student_data['Avg Duration per Session']:.2f} minutes")
            print(f"\nPrediction: {'ELIGIBLE for Certificate' if prediction == 1 else 'NOT ELIGIBLE for Certificate'}")
            print(f"Probability of Eligibility: {probability[1]:.2%}")
            print(f"Probability of Not Eligible: {probability[0]:.2%}")
            
            # Ask if user wants to continue
            continue_input = input("\nPredict another student? (yes/no): ").lower().strip()
            if continue_input != 'yes':
                print("Thank you for using the Certificate Eligibility Predictor!")
                break
                
    except Exception as e:
        print(f"Error during prediction: {e}")
        print("Make sure you have trained the model first by running train_model.py")

def batch_prediction(csv_path):
    """
    Batch prediction mode for CSV file.
    
    Args:
        csv_path: Path to CSV file with student data
    """
    try:
        # Load model
        print("Loading trained model...")
        model, scaler, feature_names = load_model()
        print("Model loaded successfully!")
        
        # Predict
        print(f"Processing {csv_path}...")
        results_df = predict_from_csv(model, scaler, feature_names, csv_path)
        
        # Save results
        output_path = csv_path.replace('.csv', '_predictions.csv')
        results_df.to_csv(output_path, index=False)
        
        print(f"Predictions saved to {output_path}")
        
        # Summary
        eligible_count = results_df['Predicted_Eligible'].sum()
        total_count = len(results_df)
        print(f"\nSummary: {eligible_count}/{total_count} students predicted as eligible ({eligible_count/total_count*100:.1f}%)")
        
    except Exception as e:
        print(f"Error during batch prediction: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Batch mode
        csv_path = sys.argv[1]
        batch_prediction(csv_path)
    else:
        # Interactive mode
        interactive_prediction()
