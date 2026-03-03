# Fitness Level Predictor (Flask + KNN)

Files added:

- `save_model.py`: trains a KNN model, fits `StandardScaler` and `LabelEncoder`, and saves `model.pkl`, `scaler.pkl`, and `le.pkl`.
- `app.py`: Flask app that loads the pickled artifacts and exposes `/predict` POST route.
- `templates/index.html`: frontend form and JS to call `/predict` and display the result.
- `requirements.txt`: Python dependencies.

Quick start:

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create model artifacts (runs training once):

```bash
python save_model.py
```

3. Run the web app:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000/` in your browser.

Notes:
- If `workout.csv` isn't in the project root, update the path in `save_model.py` or place the file next to the script. The script already checks the common OneDrive path used in the notebook attachment.
