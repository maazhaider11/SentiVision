"""
Data preprocessing utilities: text cleaning and MVSA dataset download helper.
"""

import re
import os
import zipfile
import urllib.request
from pathlib import Path


def clean_tweet(text: str) -> str:
    """Clean raw tweet text for model input."""
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"@\w+", "@user", text)               # anonymize mentions
    text = re.sub(r"#(\w+)", r"\1", text)               # strip hashtag symbol
    text = re.sub(r"&amp;|&lt;|&gt;", "", text)         # strip HTML entities
    text = re.sub(r"\s+", " ", text).strip()            # normalize whitespace
    return text


def download_mvsa_single(dest_dir: str = "data") -> None:
    """
    Download and extract the MVSA-Single dataset.
    Register at http://mvsa.nlpir.org/ to get the download link,
    then place it as 'data/mvsa_single.zip'.

    This function extracts it if already downloaded.
    """
    dest = Path(dest_dir)
    zip_path = dest / "mvsa_single.zip"

    if not zip_path.exists():
        print(
            "MVSA-Single dataset not found.\n"
            "Please download from: http://mvsa.nlpir.org/\n"
            f"and place the zip at: {zip_path.resolve()}"
        )
        return

    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    print("Done.")


def build_labels_csv(mvsa_dir: str, output_csv: str = "data/labels.csv") -> None:
    """
    Parse MVSA-Single annotations into a unified labels.csv.
    Expected MVSA structure:
      mvsa_single/
        data/<id>.jpg
        data/<id>.txt
        labelResultAll.txt   (id  text_label  image_label)
    """
    import pandas as pd

    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    ann_path = Path(mvsa_dir) / "labelResultAll.txt"
    data_dir = Path(mvsa_dir) / "data"

    records = []
    with open(ann_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            sample_id, text_label, image_label = parts[0], parts[1].lower(), parts[2].lower()

            # Read associated text
            txt_file = data_dir / f"{sample_id}.txt"
            try:
                with open(txt_file, encoding="utf-8", errors="ignore") as tf:
                    text = clean_tweet(tf.read())
            except FileNotFoundError:
                continue

            # Use majority / text label as ground truth
            if text_label not in label_map:
                continue
            records.append({
                "id": sample_id,
                "text": text,
                "label": label_map[text_label],
            })

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} samples to {output_csv}")
