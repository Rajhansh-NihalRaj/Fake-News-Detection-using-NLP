import os
import pandas as pd

from sklearn.model_selection import train_test_split


INPUT_FILE = "data/processed/clean_dataset.csv"
OUTPUT_DIR = "data/processed"


def main():

    df = pd.read_csv(INPUT_FILE)

    print("Original dataset:")
    print(df.shape)

    print("\nClass distribution:")
    print(df["label_name"].value_counts())

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["label"]
    )

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["label"]
    )

    train_df.to_csv(
        os.path.join(OUTPUT_DIR, "train.csv"),
        index=False
    )

    validation_df.to_csv(
        os.path.join(OUTPUT_DIR, "validation.csv"),
        index=False
    )

    test_df.to_csv(
        os.path.join(OUTPUT_DIR, "test.csv"),
        index=False
    )

    print("\n" + "=" * 60)
    print("DATA SPLIT COMPLETE")
    print("=" * 60)

    print("\nTraining:")
    print(train_df.shape)
    print(train_df["label_name"].value_counts())

    print("\nValidation:")
    print(validation_df.shape)
    print(validation_df["label_name"].value_counts())

    print("\nTesting:")
    print(test_df.shape)
    print(test_df["label_name"].value_counts())


if __name__ == "__main__":
    main()