import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load feature dataset
data = pd.read_csv("dental_features.csv")

# Input feature (X) and label (y)
X = data[["mandible_angle"]]
y = data["label"]

# Train KNN model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Save trained model
joblib.dump(model, "dental_ml_model.pkl")

print("ML model trained and saved successfully!")
