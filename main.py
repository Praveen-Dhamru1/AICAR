from fastapi import FastAPI, Security, HTTPException, File, UploadFile, Depends
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI()

# 1. Enable CORS (Allows your web UI to talk to this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all websites to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. API Key Security
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)

async def get_api_key(api_key_header: str = Security(api_key_header)):
    # In production, check against your environment variables
    return api_key_header 

# 3. Load the Model
model = tf.keras.models.load_model("best_model_v1.h5")

# 4. The Image Prediction Endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...), api_key: str = Depends(get_api_key)):
    try:
        # Read the uploaded image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # ⚠️ CHANGE THIS: Resize to match your model's expected input shape!
        image = image.resize((224, 224)) 
        
        # Convert image to numpy array and normalize (0 to 1)
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
        
        # Make prediction
        prediction = model.predict(img_array)
        
        return {"prediction": prediction.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
