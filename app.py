import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load Random Forest model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "rf_model.pkl")
model = joblib.load(model_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = None
    probability_text = None

    if request.method == 'POST':
        try:
            # Read input features from the form
            features = [
                float(request.form['temperature']),
                float(request.form['pressure']),
                float(request.form['vibration']),
                float(request.form['humidity']),
                float(request.form['current_load']),
                float(request.form['motor_speed']),
                float(request.form['oil_level']),
                float(request.form['failure_now'])
            ]

            # Convert to 2D array
            features_array = np.array(features).reshape(1, -1)

            # Predict class and probability
            pred = model.predict(features_array)[0]
            prob = model.predict_proba(features_array)[0][1]  # probability of failure
            probability_percent = round(prob * 100, 2)

            # Set display text
            if pred == 1:
                prediction_text = "Machine will FAIL in next 24 hours"
                probability_text = f"Chance of failure: {probability_percent}%"
            else:
                prediction_text = "Machine is NORMAL"
                probability_text = f"Chance of failure: {probability_percent}%"

        except Exception as e:
            prediction_text = f"Error: {e}"
            probability_text = None

    return render_template('index.html', prediction=prediction_text, probability=probability_text)

if __name__ == '__main__':
    app.run(debug=True)
