from __future__ import annotations

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="AutoML-lite Inference API", version="1.0.0")

MODEL_PATH = "models/model.joblib"


class PredictRequest(BaseModel):
    # California Housing features
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


@app.get("/health")
def health():
    return {"ok": True, "model_path": MODEL_PATH}


@app.post("/predict")
def predict(req: PredictRequest):
    model = joblib.load(MODEL_PATH)
    X = np.array(
        [
            [
                req.MedInc,
                req.HouseAge,
                req.AveRooms,
                req.AveBedrms,
                req.Population,
                req.AveOccup,
                req.Latitude,
                req.Longitude,
            ]
        ],
        dtype=float,
    )
    # model expects a DataFrame with columns; but Pipeline can handle ndarray if preprocessing is consistent.
    y = float(model.predict(X)[0])
    return {"prediction": y}
