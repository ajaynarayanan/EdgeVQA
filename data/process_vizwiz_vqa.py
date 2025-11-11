#!/usr/bin/env python3
"""
EdgeVQA — Process VizWiz archives into a normalized tree and HF datasets.

This script:
  1) Extracts Annotations.zip → train/annotations.json, val/annotations.json, test/questions.json
  2) Extracts image zips (if present) → {train,val,test}/images/
  3) Builds Hugging Face datasets on disk:
       data/processed/hf/vizwiz_vqa/{train,val,test}/

Run from repo root after downloading:
  python ./data/process_vizwiz_vqa.py \
    --raw-dir ./data/raw/vizwiz \
    --out-dir ./data/processed/hf/vizwiz_vqa \
"""

import argparse
import json
import logging
import re
from sklearn.model_selection import train_test_split
import numpy as np
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from datasets import Dataset, Features, Value, Sequence, Image, DatasetDict

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")

# -------- helpers: archives -------- #

def extract_annotations_zip(zip_path: Path, out_train: Path, out_val: Path, out_test_q: Path):
    if not zip_path.exists():
        raise FileNotFoundError(f"Annotations zip not found: {zip_path}")
    logging.info(f"Extracting annotations from {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        def extract(member: str, outp: Path):
            outp.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(outp, "wb") as dst:
                dst.write(src.read())
            logging.info(f"→ {member} → {outp}")

        extract("train.json", out_train)
        extract("val.json",   out_val)
        extract("test.json",  out_test_q)

def extract_images(zip_path: Path, dest_images: Path):
    dest_images.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        logging.warning(f"Images source missing, skipping: {zip_path}")
        return

    if zip_path.suffix.lower() != ".zip":
        raise ValueError(f"Unsupported images source: {zip_path}")
    
    with zipfile.ZipFile(zip_path, "r") as zf:
        def extract(member: str, outp: Path):
            with zf.open(member, "r") as src, open(outp, "wb") as dst:
                dst.write(src.read())
            
        for fname in zf.namelist():
            if fname.endswith(".jpg") or fname.endswith(".jpeg"):
                extract(fname, dest_images / fname.split("/")[-1])

        logging.info(f"Extracted {zip_path} → {dest_images}")

# -------- helpers: dataset build -------- #

def _load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def build_split_examples(split_root: Path, split: str) -> List[Dict]:
    imgs_dir = split_root / "images"
    if split == "test":
        questions_json = split_root / "questions.json"
    else:
        questions_json = split_root / "annotations.json"

    if not questions_json.exists():
        logging.warning(f"No test questions at {questions_json}; skipping test.")
        return []
    
    qj = _load_json(questions_json)
    out = []

    for q in qj:
        image_fname = q["image"]
        img_path = imgs_dir / image_fname
        out.append({
            "image": str(img_path),
            "question": q["question"],
            "answers": q.get("answers", []),
            "answer_type": q.get("answer_type", ''),
            "answerable": q.get("answerable", -1)
        })
    logging.info(f"num samples in {split} : , {len(out)}")

    features = Features({
        "image": Value("string"),          # stores path; loads lazily
        "question": Value("string"),
        "answers": Sequence(Value("string")),
        "answer_type": Value("string"),
        "answerable": Value("int32"),
    })

    ds = Dataset.from_list(out)#, features=features)

    return ds

def save_ds(ds: Dataset, out_root: Path): 
    out_root.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_root))
    logging.info(f"💾 Saved HF dataset → {out_root}")

# -------- main -------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True, help="e.g., data/raw/vizwiz")
    ap.add_argument("--out-dir", type=Path, required=True, help="e.g., data/processed/hf/vizwiz_vqa")
    args = ap.parse_args()

    raw = args.raw_dir
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Extract annotations
    extract_annotations_zip(
        raw / "Annotations.zip",
        raw / "train" / "annotations.json",
        raw / "val"   / "annotations.json",
        raw / "test"  / "questions.json",
    )

    # # 2) Extract images if zips are present
    extract_images(raw / "train.zip", raw / "train" / "images")
    extract_images(raw / "val.zip",   raw / "val"   / "images")
    extract_images(raw / "test.zip",  raw / "test"  / "images")

    # 3) Build HF datasets
    splits_present = [s for s in ("val", "test", "train",) if (raw / s).exists()]
    if not splits_present:
        raise SystemExit(f"No splits found under {raw}")

    split_ds = {}
    for split in splits_present:
        logging.info(f"🧱 Building split: {split}")
        split_ds[split] = build_split_examples(raw / split, split)

    # test split doesn't have any golden lables, so we will split, train -> train + val, and val -> test 
    logging.info("📊 Splitting train into train/val, stratified by 'answerable' and reassigning val→test")

    # stratified indices from scikit-learn
    y = np.array(split_ds["train"]["answerable"])
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=42
    )

    # new splits
    new_train = split_ds["train"].select(train_idx)
    new_val   = split_ds["train"].select(val_idx)

    # backup and rewire splits
    split_ds["test_old"] = split_ds.get("test", None)
    split_ds["test"] = split_ds.get("val", new_val)
    split_ds["train"], split_ds["val"] = new_train, new_val


    ds = DatasetDict(split_ds)
    save_ds(ds, out_root)

    logging.info("✅ Processing complete.")
    logging.info(f"HuggingFace datasets at: {out_root} (train/ val/ test/)")

if __name__ == "__main__":
    main()
