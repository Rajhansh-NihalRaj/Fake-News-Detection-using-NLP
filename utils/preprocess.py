import re
import pandas as pd

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


INPUT_FILE = "data/processed/dataset.csv"
OUTPUT_FILE = "data/processed/clean_dataset.csv"


stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def clean_text(text):

    text = str(text)

    text = text.lower()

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

    tokens = word_tokenize(text)

    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)


def main():

    print("Loading dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Original dataset shape: {df.shape}")

    print("Cleaning article text...")

    df["clean_text"] = df["text"].apply(
        clean_text
    )

    df = df[
        df["clean_text"].str.len() >= 50
    ].copy()

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print()
    print("=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)

    print(f"Final dataset shape: {df.shape}")

    print()
    print("Class distribution:")

    print(
        df["label_name"].value_counts()
    )

    print()
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()