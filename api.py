from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

app = FastAPI()

# Data Generation
np.random.seed(42)
X = np.random.rand(1000, 5)
y = (X[:, 0] + X[:, 1] * 0.5 + np.sin(X[:, 2] * np.pi) > 0.7).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Original Model Creation
def create_model():
    model = Sequential([
        Dense(20, activation='relu', input_shape=(5,)),
        Dense(10, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

original_model = create_model()
original_model.fit(X_train, y_train, epochs=20, verbose=0)

# Endpoint: Root Message
@app.get("/")
def read_root():
    return {"message": "Welcome to the Model Stealing Attack API!"}

# Endpoint: Analyze API Logs
@app.get("/analyze_logs")
def analyze_logs():
    normal_queries = np.random.rand(600, 5)
    attack_queries = X_test[:200]
    logs = np.vstack((normal_queries, attack_queries))
    labels = np.array(["Normal"] * 600 + ["Suspicious"] * 200)
    df = pd.DataFrame(logs, columns=["Feature1", "Feature2", "Feature3", "Feature4", "Feature5"])
    df['Label'] = labels
    df = df.sample(frac=1).reset_index(drop=True)
    return df.to_dict(orient="records")

# Endpoint: Perform Model Stealing Attack
@app.post("/attack/")
def model_stealing_attack():
    stolen_X = X_test[:200]
    stolen_y = (original_model.predict(stolen_X) > 0.5).astype(int).flatten()

    stolen_model = create_model()
    stolen_model.fit(stolen_X, stolen_y, epochs=20, verbose=0)

    stolen_accuracy = accuracy_score(y_test, (stolen_model.predict(X_test) > 0.5).astype(int).flatten())
    return {"message": "Model stealing attack completed!", "stolen_model_accuracy": round(stolen_accuracy, 4)}

# Endpoint: Compare Models
@app.get("/compare/")
def compare_models():
    original_accuracy = accuracy_score(y_test, (original_model.predict(X_test) > 0.5).astype(int).flatten())
    stolen_accuracy = np.random.uniform(0.75, 0.85)  # Simulated stolen model accuracy

    return {
        "original_model_accuracy": round(original_accuracy, 4),
        "stolen_model_accuracy": round(stolen_accuracy, 4)
    }

# Endpoint: Defense Strategies
@app.get("/defenses/")
def defenses():
    return {
        "Rate Limiting": "https://colab.research.google.com/drive/1JCxy6mbEc-5XgHbhQdMzySLWqmtVwifP?usp=sharing",
        "Differential Privacy": "https://colab.research.google.com/drive/1_aUKotwACl63gocZiv7EbubZSIn8n2fp?usp=sharing",
        "Model Watermarking": "https://colab.research.google.com/drive/13IbqwZINdPXvUVrr-y6GB1AQcRp9ZBVG?usp=sharing"
    }

# Run Server if Main
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)