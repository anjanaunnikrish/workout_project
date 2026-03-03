import os
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def find_csv():
    candidates = [
        'workout.csv',
        r'C:\Users\Anjan\OneDrive\Documents\workout.csv'
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError('workout.csv not found. Place it next to this script or update the path.')


def main():
    csv_path = find_csv()
    df = pd.read_csv(csv_path)

    le = LabelEncoder()
    df['Fitness_Level_enc'] = le.fit_transform(df['Fitness_Level'])

    X = df.iloc[:, 0:5]
    y = df['Fitness_Level_enc']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_scaled, y)

    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('le.pkl', 'wb') as f:
        pickle.dump(le, f)

    print('Saved model.pkl, scaler.pkl, le.pkl')


if __name__ == '__main__':
    main()
