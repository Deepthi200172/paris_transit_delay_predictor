# src/serve_app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, numpy as np, torch
from torch import nn

# ---------- 1️⃣ Define input data model ----------
class TripInput(BaseModel):
    line_id: str
    station_id: str
    direction: str
    weekday: str
    headway_sec: float
    temp_c: float
    precip_mm: float
    is_rush_hour: int

# ---------- 2️⃣ Initialize FastAPI ----------
app = FastAPI(title="Paris Transit Delay Predictor 🚆")

# ---------- 3️⃣ Load encoder, scaler, model ----------
encoder = joblib.load("artifacts/encoder.joblib")
scaler  = joblib.load("artifacts/scaler.joblib")

in_features = len(encoder.get_feature_names_out()) + len(scaler.feature_names_in_)
model = nn.Sequential(
    nn.Linear(in_features, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
model.load_state_dict(torch.load("artifacts/model.pt", map_location="cpu"))
model.eval()

# ---------- 4️⃣ Define endpoints ----------
@app.get("/")
def root():
    return {"message": "Paris Transit Delay API is running 🚆"}

@app.post("/predict")
def predict(trip: TripInput):
    # Prepare categorical & numeric arrays
    cat = np.array([[trip.line_id, trip.station_id, trip.direction, trip.weekday]])
    num = np.array([[trip.headway_sec, trip.temp_c, trip.precip_mm, trip.is_rush_hour]])

    # Apply same preprocessing as training
    X_cat = encoder.transform(cat)
    X_num = scaler.transform(num)
    X = np.hstack([X_cat, X_num])

    # Run model
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).item()

    return {
        "delay_probability": round(prob, 3),
        "predicted_label": int(prob > 0.5)
    }
