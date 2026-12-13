import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


TRAIN_FILE = "data/processed/train.csv"
VALIDATION_FILE = "data/processed/validation.csv"
TEST_FILE = "data/processed/test.csv"

MODEL_DIR = "models/saved"


def main():

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df["clean_text"].fillna("")
    y_train = train_df["label"]

    X_validation = validation_df["clean_text"].fillna("")
    y_validation = validation_df["label"]

    X_test = test_df["clean_text"].fillna("")
    y_test = test_df["label"]

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_validation))
    print("Test samples:", len(X_test))

    print("\nCreating TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_validation_tfidf = vectorizer.transform(X_validation)
    X_test_tfidf = vectorizer.transform(X_test)

    print("TF-IDF training shape:", X_train_tfidf.shape)

    print("\nTraining Logistic Regression...")

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(
        X_train_tfidf,
        y_train
    )

    print("\nValidation results:")

    validation_predictions = model.predict(
        X_validation_tfidf
    )

    print(
        classification_report(
            y_validation,
            validation_predictions,
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    print("Validation confusion matrix:")
    print(
        confusion_matrix(
            y_validation,
            validation_predictions
        )
    )

    print("\nTest results:")

    test_predictions = model.predict(
        X_test_tfidf
    )

    accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    print("Confusion matrix:")

    print(
        confusion_matrix(
            y_test,
            test_predictions
        )
    )

    vectorizer_path = os.path.join(
        MODEL_DIR,
        "tfidf_vectorizer.joblib"
    )

    model_path = os.path.join(
        MODEL_DIR,
        "logistic_regression.joblib"
    )

    joblib.dump(
        vectorizer,
        vectorizer_path
    )

    joblib.dump(
        model,
        model_path
    )

    print("\nSaved:")
    print(vectorizer_path)
    print(model_path)


if __name__ == "__main__":
    main()