from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
import numpy as np
import uvicorn
import os

# ---------------------- #
#  Load Your Model     #
# ---------------------- #
MODEL_PATH = "original_model.h5"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(" original_model.h5 not found. Please train and save the model.")

model = load_model(MODEL_PATH)

# ---------------------- #
#  FastAPI Setup       #
# ---------------------- #
app = FastAPI(title="Model Stealing API", description="Serves predictions for model stealing lab")

# Optional: Allow cross-origin (e.g., Colab or Streamlit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------- #
# 🔍 API Schemas         #
# ---------------------- #
class QueryRequest(BaseModel):
    inputs: list  # Expecting list of lists

# ---------------------- #
# ✅ Root Route          #
# ---------------------- #
@app.get("/")
def read_root():
    return {"message": "✅ Model API is running."}

# ---------------------- #
# 🔮 Predict Route       #
# ---------------------- #
@app.post("/predict")
def predict(request: QueryRequest):
    try:
        X = np.array(request.inputs)
        if X.ndim != 2 or X.shape[1] != 5:
            raise ValueError("Each input must have exactly 5 features.")

        predictions = model.predict(X).flatten().tolist()
        return {"predictions": predictions}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ---------------------- #
# 🏁 Run Dev Server      #
# ---------------------- #
if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=5000, reload=True)
