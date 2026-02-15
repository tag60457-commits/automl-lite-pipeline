from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainReport:
    model: str
    mae: float
    r2: float
    n_train: int
    n_test: int
    random_state: int


def main():
    random_state = int(os.getenv("SEED", "42"))

    ds = fetch_california_housing(as_frame=True)
    X = ds.data
    y = ds.target

    num_features = list(X.columns)

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_features,
            )
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=random_state,
        n_jobs=-1,
        max_depth=None,
    )

    pipe = Pipeline(steps=[("pre", pre), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    report = TrainReport(
        model="RandomForestRegressor",
        mae=float(mean_absolute_error(y_test, pred)),
        r2=float(r2_score(y_test, pred)),
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        random_state=random_state,
    )

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/model.joblib")
    with open("models/report.json", "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)

    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
