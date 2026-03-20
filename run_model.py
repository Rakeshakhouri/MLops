import pickle
import numpy as np

# Load model
with open("artifacts/model.pkl", "rb") as f:
    model = pickle.load(f)

print("Model loaded successfully")

# Sample input (sepal length, sepal width, petal length, petal width)
sample = np.array([[5.1, 3.5, 1.4, 0.2]])

# Prediction
prediction = model.predict(sample)

print("Prediction:", prediction)

# Convert to class name
classes = ["Setosa", "Versicolor", "Virginica"]

print("Predicted Flower:", classes[prediction[0]])