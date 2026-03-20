from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from tensorflow.keras.models import load_model

# Initialize app
app = FastAPI()

# Load model
model = load_model("best_model_v1.h5")

# Define input format
class InputData(BaseModel):
    data: list  # Example: [0.1, 0.2, 0.3, ...]

@app.get("/")
def home():
    return {"message": "Model API is running"}

@app.post("/predict")
def predict(input_data: InputData):
    try:
        # Convert input to numpy array
        data = np.array(input_data.data)

        # Reshape if needed (IMPORTANT)
        data = data.reshape(1, -1)

        # Prediction
        prediction = model.predict(data)

        return {
            "prediction": prediction.tolist()
        }

    except Exception as e:
        return {"error": str(e)}