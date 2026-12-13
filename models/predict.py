import joblib
import re


VECTORIZER_FILE = "models/saved/tfidf_vectorizer.joblib"
MODEL_FILE = "models/saved/logistic_regression.joblib"


def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def predict_news(text):

    vectorizer = joblib.load(
        VECTORIZER_FILE
    )

    model = joblib.load(
        MODEL_FILE
    )

    cleaned_text = preprocess_text(
        text
    )

    features = vectorizer.transform(
        [cleaned_text]
    )

    prediction = model.predict(
        features
    )[0]

    probabilities = model.predict_proba(
        features
    )[0]

    fake_probability = probabilities[0]
    real_probability = probabilities[1]

    if prediction == 0:

        label = "FAKE"
        confidence = fake_probability

    else:

        label = "REAL"
        confidence = real_probability

    return {
        "prediction": label,
        "confidence": float(confidence),
        "fake_probability": float(
            fake_probability
        ),
        "real_probability": float(
            real_probability
        )
    }


if __name__ == "__main__":

    print("=" * 60)
    print("FAKE NEWS DETECTOR")
    print("=" * 60)

    text = input(
        "\nEnter news article text:\n"
    )

    result = predict_news(text)

    print("\nPrediction:")
    print(
        result["prediction"]
    )

    print(
        f"Confidence: "
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        f"Fake probability: "
        f"{result['fake_probability'] * 100:.2f}%"
    )

    print(
        f"Real probability: "
        f"{result['real_probability'] * 100:.2f}%"
    )