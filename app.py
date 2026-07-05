from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Load the trained model once, when the app starts
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI(title="Iris Classifier API")

# Define the expected input shape using Pydantic
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Map numeric predictions back to species names
species_names = ["setosa", "versicolor", "virginica"]

@app.get("/")
def read_root():
    return {"message": "Iris Classifier API is running"}

@app.post("/predict")
def predict(features: IrisFeatures):
    input_data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    prediction = model.predict(input_data)[0]
    return {"predicted_class": int(prediction), "predicted_species": species_names[prediction]}
