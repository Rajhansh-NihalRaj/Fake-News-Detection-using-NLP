import joblib

from lime.lime_text import LimeTextExplainer


VECTORIZER_FILE = "models/saved/tfidf_vectorizer.joblib"
MODEL_FILE = "models/saved/logistic_regression.joblib"


def load_model():

    vectorizer = joblib.load(
        VECTORIZER_FILE
    )

    model = joblib.load(
        MODEL_FILE
    )

    return vectorizer, model


def explain_prediction(text, num_features=10):

    vectorizer, model = load_model()

    explainer = LimeTextExplainer(
        class_names=[
            "Fake",
            "Real"
        ]
    )

    def predict_proba(texts):

        features = vectorizer.transform(
            texts
        )

        return model.predict_proba(
            features
        )

    explanation = explainer.explain_instance(
        text,
        predict_proba,
        num_features=num_features
    )

    return explanation.as_list()


if __name__ == "__main__":

    print("=" * 60)
    print("LIME FAKE NEWS EXPLAINER")
    print("=" * 60)

    text = input(
        "\nEnter news article text:\n"
    )

    results = explain_prediction(
        text,
        num_features=10
    )

    print("\nImportant words:")

    for word, weight in results:

        print(
            f"{word:25s} {weight:+.4f}"
        )