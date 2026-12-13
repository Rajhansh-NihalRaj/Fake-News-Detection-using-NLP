import json
import os
import sys

import pandas as pd


FAKENEWSNET_ROOT = os.path.expanduser("~/Desktop/FakeNewsNet")
FAKENEWSNET_CODE = os.path.join(
    FAKENEWSNET_ROOT,
    "code"
)

sys.path.insert(0, FAKENEWSNET_CODE)

from news_content_collection import crawl_news_article

PROJECT_ROOT = os.path.expanduser("~/Desktop/fake-news-detection")

DATASET_DIR = os.path.join(FAKENEWSNET_ROOT, "dataset")
OUTPUT_DIR = os.path.join(
    FAKENEWSNET_ROOT,
    "code",
    "fakenewsnet_dataset"
)

DATASETS = [
    ("politifact", "fake", "politifact_fake.csv"),
    ("politifact", "real", "politifact_real.csv"),
    ("gossipcop", "fake", "gossipcop_fake.csv"),
    ("gossipcop", "real", "gossipcop_real.csv"),
]

MIN_TEXT_LENGTH = 100


def collect_dataset(news_source, label, csv_file):
    csv_path = os.path.join(DATASET_DIR, csv_file)

    df = pd.read_csv(csv_path)

    output_dir = os.path.join(
        OUTPUT_DIR,
        news_source,
        label
    )

    os.makedirs(output_dir, exist_ok=True)

    total = len(df)
    skipped = 0
    downloaded = 0
    failed = 0

    print()
    print("=" * 60)
    print(f"Dataset: {news_source} - {label}")
    print(f"Total records: {total}")
    print("=" * 60)

    for index, row in df.iterrows():

        news_id = str(row["id"])
        news_url = str(row["news_url"])

        article_dir = os.path.join(
            output_dir,
            news_id
        )

        article_file = os.path.join(
            article_dir,
            "news content.json"
        )

        os.makedirs(article_dir, exist_ok=True)

        # Skip already downloaded usable articles
        if os.path.exists(article_file):

            try:
                with open(article_file, "r", encoding="utf-8") as f:
                    existing_article = json.load(f)

                existing_text = str(
                    existing_article.get("text", "")
                ).strip()

                if len(existing_text) >= MIN_TEXT_LENGTH:
                    skipped += 1
                    continue

            except Exception:
                pass

        print(
            f"[{index + 1}/{total}] "
            f"{news_source}/{label}/{news_id}"
        )

        try:

            article = crawl_news_article(news_url)

            if article:

                text = str(
                    article.get("text", "")
                ).strip()

                if len(text) >= MIN_TEXT_LENGTH:

                    with open(
                        article_file,
                        "w",
                        encoding="utf-8"
                    ) as f:

                        json.dump(
                            article,
                            f,
                            ensure_ascii=False,
                            indent=2
                        )

                    downloaded += 1

                    print(
                        f"  SUCCESS - {len(text)} characters"
                    )

                else:

                    failed += 1

                    print(
                        "  FAILED - article text too short"
                    )

            else:

                failed += 1

                print(
                    "  FAILED - article unavailable"
                )

        except Exception as e:

            failed += 1

            print(
                f"  ERROR - {type(e).__name__}: {e}"
            )

    print()
    print(f"Finished: {news_source}/{label}")
    print(f"Skipped existing: {skipped}")
    print(f"New downloads: {downloaded}")
    print(f"Failed: {failed}")


def main():

    print("=" * 60)
    print("FakeNewsNet Resumable Article Collector")
    print("=" * 60)

    for news_source, label, csv_file in DATASETS:

        collect_dataset(
            news_source,
            label,
            csv_file
        )

    print()
    print("=" * 60)
    print("COLLECTION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()