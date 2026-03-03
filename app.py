from flask import Flask, request, jsonify, render_template

# Optional CORS support: try to import `flask_cors`, but don't crash if it's not installed.
try:
    from flask_cors import CORS
except Exception:
    CORS = None
import pickle
import numpy as np
import os

app = Flask(__name__)
if CORS is not None:
    CORS(app)

def load_artifacts():
    for fname in ('model.pkl', 'scaler.pkl', 'le.pkl'):
        if not os.path.exists(fname):
            raise FileNotFoundError(f"{fname} not found. Run save_model.py to create it.")
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('le.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, scaler, le


model, scaler, le = load_artifacts()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    required = ['Age', 'BMI', 'Resting_Heart_Rate', 'Weekly_Workout_Hours', 'Daily_Steps']
    try:
        values = [float(data[k]) for k in required]
    except Exception as e:
        return jsonify({'error': 'Invalid or missing fields', 'details': str(e)}), 400

    arr = np.array(values).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    pred_enc = model.predict(arr_scaled)
    pred_label = le.inverse_transform(pred_enc)[0]
    return jsonify({'prediction': pred_label})


if __name__ == '__main__':
    app.run(debug=True)
