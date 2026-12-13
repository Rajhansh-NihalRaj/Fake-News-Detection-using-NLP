MODEL_RESULTS = [
    {
        "name": "TF-IDF + Logistic Regression",
        "short_name": "Logistic Regression",
        "type": "Machine Learning",
        "feature_extraction": "TF-IDF",
        "accuracy": 81.25,
        "precision": 80.00,
        "recall": 66.67,
        "f1_score": 72.73,
        "best": True
    },
    {
        "name": "BiLSTM",
        "short_name": "BiLSTM",
        "type": "Deep Learning",
        "feature_extraction": "Word Embedding",
        "accuracy": 62.50,
        "precision": None,
        "recall": None,
        "f1_score": 60.00,
        "best": False
    },
    {
        "name": "Improved BiLSTM",
        "short_name": "Improved BiLSTM",
        "type": "Deep Learning",
        "feature_extraction": "Word Embedding",
        "accuracy": 43.75,
        "precision": None,
        "recall": None,
        "f1_score": 43.00,
        "best": False
    }
]


def get_model_results():
    return MODEL_RESULTS


def get_best_model():
    return max(
        MODEL_RESULTS,
        key=lambda model: model["accuracy"]
    )