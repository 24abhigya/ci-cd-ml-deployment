import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request
from joblib import dump, load
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = Path(os.environ.get("MODEL_PATH", Path(__file__).with_name("model.joblib")))
FEATURE_COUNT = 4
TARGET_NAMES = ("setosa", "versicolor", "virginica")


def _train_default_model():
    data = load_iris()
    clf = RandomForestClassifier(n_estimators=120, random_state=42)
    clf.fit(data.data, data.target)
    return clf


def load_model(path=MODEL_PATH):
    if path.exists():
        return load(path)
    clf = _train_default_model()
    try:
        dump(clf, path)
    except OSError:
        pass
    return clf


def _parse_features(payload):
    if not isinstance(payload, dict) or "features" not in payload:
        return None, "request body must be a JSON object with a 'features' field"
    features = payload["features"]
    if not isinstance(features, list) or len(features) != FEATURE_COUNT:
        return None, f"'features' must be a list of {FEATURE_COUNT} numbers"
    try:
        return [float(x) for x in features], None
    except (TypeError, ValueError):
        return None, "'features' must contain only numeric values"


def create_app(model=None):
    app = Flask(__name__)
    app.config["MODEL"] = model if model is not None else load_model()

    @app.get("/health")
    def health():
        return {"status": "ok"}, 200

    @app.post("/predict")
    def predict():
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json"), 415

        vector, error = _parse_features(request.get_json(silent=True))
        if error is not None:
            return jsonify(error=error), 400

        clf = app.config["MODEL"]
        proba = clf.predict_proba([vector])[0]
        idx = int(np.argmax(proba))
        return jsonify(
            prediction=idx,
            label=TARGET_NAMES[idx],
            confidence=round(float(proba[idx]), 4),
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
