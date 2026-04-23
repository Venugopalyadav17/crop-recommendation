import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

intercrop = {
    "rice": "green gram",
    "maize": "beans",
    "cotton": "groundnut",
    "cabbage": "carrot",
    "tomato": "onion",
    "potato": "peas",
    "chickpea": "mustard"
}

# Load dataset
data = pd.read_csv("Crop_recommendation.csv")

print(data.head())

# Split features and label
X = data.drop("label", axis=1)
y = data["label"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Model
model = RandomForestClassifier()
model.fit(X_train,y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
print("Accuracy:",accuracy_score(y_test,pred))

# Example prediction
sample = pd.DataFrame([[90,42,43,20.8,82,6.5,202]],
columns=['N','P','K','temperature','humidity','ph','rainfall'])

prediction = model.predict(sample)

print("Recommended Crop:", prediction)

import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='label',data=data)
plt.xticks(rotation=90)
plt.show()

rf = RandomForestClassifier()
rf.fit(X_train,y_train)

dt = DecisionTreeClassifier()
dt.fit(X_train,y_train)

knn = KNeighborsClassifier()
knn.fit(X_train,y_train)
from sklearn.metrics import accuracy_score

rf_pred = rf.predict(X_test)
dt_pred = dt.predict(X_test)
knn_pred = knn.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)
dt_acc = accuracy_score(y_test, dt_pred)
knn_acc = accuracy_score(y_test, knn_pred)

print("Random Forest Accuracy:", rf_acc)
print("Decision Tree Accuracy:", dt_acc)
print("KNN Accuracy:", knn_acc)

import matplotlib.pyplot as plt

models = ['RandomForest','DecisionTree','KNN']
scores = [rf_acc, dt_acc, knn_acc]

plt.bar(models, scores)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Models")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(data.corr(numeric_only=True), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()

print("\n--- Crop Recommendation System ---")

N = float(input("Enter Nitrogen value: "))
P = float(input("Enter Phosphorus value: "))
K = float(input("Enter Potassium value: "))
temperature = float(input("Enter Temperature: "))
humidity = float(input("Enter Humidity: "))
ph = float(input("Enter pH value: "))
rainfall = float(input("Enter Rainfall: "))

user_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
columns=['N','P','K','temperature','humidity','ph','rainfall'])

prediction = model.predict(user_data)

crop = prediction[0]
print("Recommended Crop:", crop)

if crop in intercrop:
    print("Suggested Intercrop:", intercrop[crop])
else:
    print("No intercrop suggestion available.")