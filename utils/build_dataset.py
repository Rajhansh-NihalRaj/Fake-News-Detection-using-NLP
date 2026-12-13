import json
import os
import glob
import pandas as pd


FAKENEWSNET_ROOT = os.path.expanduser("~/Desktop/FakeNewsNet")

OUTPUT_DIR = os.path.expanduser(
    "~/Desktop/fake-news-detection/data/processed"
)

SOURCE_DIR = os.path.join(
    FAKENEWSNET_ROOT,
    "code",
    "fakenewsnet_dataset"
)

MIN_TEXT_LENGTH = 100


def load_articles(news_source, label_name, label):

    directory = os.path.join(
        SOURCE_DIR,
        news_source,
        label_name
    )

    files = glob.glob(
        os.path.join(
            directory,
            "*",
            "news content.json"
        )
    )

    records = []

    for file_path in files:

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as f:

                article = json.load(f)

            text = str(
                article.get("text", "")
            ).strip()

            title = str(
                article.get("title", "")
            ).strip()

            if len(text) < MIN_TEXT_LENGTH:
                continue

            news_id = os.path.basename(
                os.path.dirname(file_path)
            )

            records.append({
                "id": news_id,
                "source": news_source,
                "label": label,
                "label_name": label_name,
                "title": title,
                "text": text,
                "url": article.get("url", ""),
                "publish_date": article.get(
                    "publish_date",
                    ""
                )
            })

        except Exception as e:

            print(
                f"Skipping {file_path}: {e}"
            )

    return records


def main():

    print("Building clean dataset...")

    fake_articles = load_articles(
        "politifact",
        "fake",
        0
    )

    real_articles = load_articles(
        "politifact",
        "real",
        1
    )

    records = fake_articles + real_articles

    df = pd.DataFrame(records)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    output_file = os.path.join(
        OUTPUT_DIR,
        "dataset.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print()
    print("=" * 60)
    print("DATASET CREATED")
    print("=" * 60)

    print(f"Total articles: {len(df)}")

    print()
    print("Class distribution:")

    print(
        df["label_name"].value_counts()
    )

    print()
    print(f"Saved to: {output_file}")

    print()
    print("Dataset shape:")
    print(df.shape)


if __name__ == "__main__":
    main()