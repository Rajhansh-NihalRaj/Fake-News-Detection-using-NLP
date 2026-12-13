from flask import Flask, request, jsonify
from flask_cors import CORS

import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from models.predict import predict_news
from utils.explain import explain_prediction
from backend.model_results import get_model_results, get_best_model


app = Flask(__name__)

CORS(app)


@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Fake News Detection API is running",
        "status": "success"
    })


@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy"
    })


@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "error": "Request body is required"
            }), 400

        text = data.get("text", "").strip()

        if not text:

            return jsonify({
                "error": "News article text is required"
            }), 400

        if len(text) < 20:

            return jsonify({
                "error": "Please enter at least 20 characters"
            }), 400

        prediction = predict_news(text)

        explanation = explain_prediction(
            text,
            num_features=10
        )

        return jsonify({

            "prediction": prediction["prediction"],

            "confidence": prediction["confidence"],

            "fake_probability": prediction[
                "fake_probability"
            ],

            "real_probability": prediction[
                "real_probability"
            ],

            "explanation": [

                {
                    "word": word,
                    "weight": weight
                }

                for word, weight in explanation

            ]

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


@app.route("/api/models", methods=["GET"])
def models():

    results = get_model_results()

    best_model = get_best_model()

    return jsonify({

        "models": results,

        "best_model": best_model

    })


if __name__ == "__main__":

    print("=" * 60)

    print("FAKE NEWS DETECTION BACKEND")

    print("=" * 60)

    print("Starting Flask server...")

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )