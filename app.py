"""
Flask web application for student eligibility checking.
Run this script to start the web server on localhost.
"""

from flask import Flask, render_template, request
from train_model import load_model
from test_model import predict_eligibility

app = Flask(__name__)

# Load model once at startup
model, scaler, feature_names = load_model()

@app.route('/')
def home():
    """Render the home page with the form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submission and return prediction."""
    try:
        # Get form data
        total_duration = float(request.form['total_duration'])
        session_count = int(request.form['session_count'])
        is_guest = request.form.get('is_guest') == 'yes'
        
        # Optional fields
        join_hour = int(request.form.get('join_hour', 0)) if request.form.get('join_hour') else 0
        join_day = int(request.form.get('join_day', 0)) if request.form.get('join_day') else 0
        has_email = request.form.get('has_email') == 'yes' if request.form.get('has_email') else True
        
        # Calculate average duration per session
        avg_duration = total_duration / session_count if session_count > 0 else 0
        
        # Prepare student data
        student_data = {
            'Total Duration (minutes)': total_duration,
            'Session Count': session_count,
            'Avg Duration per Session': avg_duration,
            'Is Guest': 1 if is_guest else 0,
            'Join Hour': join_hour,
            'Join Day': join_day,
            'Has Email': 1 if has_email else 0
        }
        
        # Make prediction
        prediction, probability = predict_eligibility(model, scaler, feature_names, student_data)
        
        # Prepare result
        result = {
            'eligible': prediction == 1,
            'confidence': f"{probability[1]:.1%}",
            'total_duration': total_duration,
            'session_count': session_count,
            'avg_duration': f"{avg_duration:.2f}"
        }
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}")

if __name__ == '__main__':
    print("Starting Flask server...")
    print("Open your browser and go to: http://localhost:5000")
    app.run(debug=True, port=5000)
