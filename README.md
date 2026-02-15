# AutoML-lite — Reproducible ML pipeline + Inference API

End-to-end example:
- Load dataset (California Housing)
- Train a model with preprocessing
- Save model + metrics report
- Serve predictions via FastAPI

## Train

```bash
cd automl-lite-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/train.py
```

This writes:
- `models/model.joblib`
- `models/report.json`

## Serve

```bash
uvicorn src.serve:app --reload --port 8001
```

## Predict

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "MedInc": 3.5,
    "HouseAge": 20,
    "AveRooms": 5.2,
    "AveBedrms": 1.0,
    "Population": 1200,
    "AveOccup": 2.8,
    "Latitude": 34.05,
    "Longitude": -118.24
  }'
```

## Upgrade ideas
- Add cross-validation + model selection
- Add MLflow experiment tracking
- Add drift checks + basic monitoring
