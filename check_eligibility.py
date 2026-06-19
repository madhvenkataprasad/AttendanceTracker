"""
Simple script to check if a student is eligible for certificate.
Run this script and enter student data to get eligibility prediction.
"""

import sys
from train_model import load_model
from test_model import predict_eligibility

def get_student_input():
    """Get student data from user input."""
    print("\n" + "="*50)
    print("STUDENT ELIGIBILITY CHECKER")
    print("="*50)
    print("\nEnter student details:\n")
    
    try:
        total_duration = float(input("Total Duration (minutes): "))
        session_count = int(input("Number of Sessions Attended: "))
        is_guest = input("Is Guest? (yes/no): ").lower().strip() == 'yes'
        
        # Optional fields
        join_hour_input = input("Join Hour (0-23, press Enter to skip): ")
        join_hour = int(join_hour_input) if join_hour_input.strip() else 0
        
        join_day_input = input("Join Day (0-6, 0=Monday, press Enter to skip): ")
        join_day = int(join_day_input) if join_day_input.strip() else 0
        
        has_email_input = input("Has Email? (yes/no, press Enter to skip): ")
        has_email = has_email_input.lower().strip() == 'yes' if has_email_input.strip() else True
        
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
        
        return student_data
        
    except ValueError as e:
        print(f"Invalid input: {e}")
        return None

def main():
    """Main function to check eligibility."""
    try:
        # Load model
        print("Loading model...")
        model, scaler, feature_names = load_model()
        print("Model loaded successfully!\n")
        
        # Get student input
        student_data = get_student_input()
        
        if student_data is None:
            print("\nPlease try again with valid inputs.")
            return
        
        # Make prediction
        prediction, probability = predict_eligibility(model, scaler, feature_names, student_data)
        
        # Display result
        print("\n" + "="*50)
        print("RESULT")
        print("="*50)
        
        if prediction == 1:
            print("✅ ELIGIBLE for Certificate")
        else:
            print("❌ NOT ELIGIBLE for Certificate")
        
        print(f"\nConfidence: {probability[1]:.1%}")
        print(f"Total Duration: {student_data['Total Duration (minutes)']} minutes")
        print(f"Sessions: {student_data['Session Count']}")
        print("="*50)
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have trained the model first by running: python main.py --mode train")

if __name__ == "__main__":
    main()
