from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

app = Flask(__name__)
CORS(app)

intercrop = {
    "rice": "green gram",
    "maize": "beans",
    "cotton": "groundnut",
    "cabbage": "carrot",
    "tomato": "onion",
    "potato": "peas",
    "chickpea": "mustard"
}

print("Loading data and training models...")

# Read dataset
data = pd.read_csv("Crop_recommendation.csv")
X = data.drop("label", axis=1)
y = data["label"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train RF
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Train DT
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# Train KNN
knn_model = KNeighborsClassifier()
knn_model.fit(X_train, y_train)

print("Models trained successfully!")

@app.route('/')
def serve_dashboard():
    # Serve the HTML frontend
    return send_from_directory('.', 'crop_dashboard.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        req = request.json
        N = float(req.get('N', 0))
        P = float(req.get('P', 0))
        K = float(req.get('K', 0))
        temperature = float(req.get('temperature', 0))
        humidity = float(req.get('humidity', 0))
        ph = float(req.get('ph', 0))
        rainfall = float(req.get('rainfall', 0))
        
        user_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                                 columns=['N','P','K','temperature','humidity','ph','rainfall'])
        
        # Get the prediction label
        rf_pred = rf_model.predict(user_data)[0]
        
        # Getting probabilistic confidences for the models to match the frontend bars
        rf_probs = rf_model.predict_proba(user_data)
        rf_conf = max(rf_probs[0]) * 100
        
        dt_probs = dt_model.predict_proba(user_data)
        dt_conf = max(dt_probs[0]) * 100
        
        knn_probs = knn_model.predict_proba(user_data)
        knn_conf = max(knn_probs[0]) * 100
        
        intercrop_suggest = intercrop.get(rf_pred, "No suggestion available")
        
        return jsonify({
            'prediction': rf_pred,
            'intercrop': intercrop_suggest,
            'confidences': {
                'rf': round(rf_conf, 1),
                'dt': round(dt_conf, 1),
                'knn': round(knn_conf, 1)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting server on http://127.0.0.1:5000 ...")
    app.run(debug=True, port=5000)
