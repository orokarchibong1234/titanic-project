from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model and encoders
MODEL_PATH = 'model/titanic_survival_model.pkl'
LE_SEX_PATH = 'model/le_sex.pkl'
LE_EMBARKED_PATH = 'model/le_embarked.pkl'

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print("Model not found. Please train the model first.")
    # In a real scenario we might exit or handle this, but for now we assume it exists
    # or will exist by the time we run.
    model = None
    le_sex = None
    le_embarked = None
else:
    model = joblib.load(MODEL_PATH)
    le_sex = joblib.load(LE_SEX_PATH)
    le_embarked = joblib.load(LE_EMBARKED_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return render_template('index.html', prediction_text="Model not loaded.")

    try:
        # Get values from form
        pclass = int(request.form['pclass'])
        sex = request.form['sex']
        age = float(request.form['age'])
        fare = float(request.form['fare'])
        embarked = request.form['embarked']

        # Preprocess
        # Encode Sex
        sex_encoded = le_sex.transform([sex])[0]
        
        # Encode Embarked
        embarked_encoded = le_embarked.transform([embarked])[0]

        # Create DataFrame for prediction
        input_data = pd.DataFrame([{
            'Pclass': pclass,
            'Sex': sex_encoded,
            'Age': age,
            'Fare': fare,
            'Embarked': embarked_encoded
        }])

        # Predict
        prediction = model.predict(input_data)[0]
        
        output = "Survived" if prediction == 1 else "Did Not Survive"
        
        return render_template('index.html', prediction_text=f'Passenger Prediction: {output}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
