#!/usr/bin/env python3
"""CGMacros_GetAnalysisData.py

Refactored from CGMacros_GetAnalysisData.ipynb into a single runnable Python script.

What it does (same as the notebook):
1) Download ConvNeXT checkpoints + Chronos checkpoint from Hugging Face.
2) Compute image embeddings (category-supervised + nutrition-aligned) and save to CSV.
3) Optionally reduce image embeddings with UMAP (1024 -> 8 dims) in-place.
4) Build multimodal analysis datasets (train/val and test) as parquet files.
5) Extract Chronos-Bolt embeddings from the wide CGM history window and write final parquet files.

Usage:
  python CGMacros_GetAnalysisData.py --cleaned-folder ... --output-folder ... --classes-txt ...
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

# ---- original imports from notebook ----
import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pathlib
from pathlib import Path
import re
import torch
import torch.nn as nn
from torchvision import transforms, models
import timm
from PIL import Image
from tqdm import tqdm
from huggingface_hub import hf_hub_download, snapshot_download
from torch.utils.data import Dataset, DataLoader
import umap
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from autogluon.timeseries.models.chronos.model import ChronosModel

cleaned_folder = "C://UCLA_FSPH/PublicData/CGMacros_clean"
output_folder = "C:/UCLA_FSPH/Glucose_Forecasting/Data/test_CleanedData"
food101_class = "C:/UCLA_FSPH/Glucose_Forecasting/Data/classes.txt"
output_image_only = output_folder + "Category_supervised.csv"
output_image_nutrition = output_folder + "Nutrition_aligned.csv"

context_length = 288  # 24 hours
prediction_length = 24  # 2 hours

# -----------------------------
# CLI / Logging
# -----------------------------

def _setup_logger(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("cgmacros")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--cleaned-folder", type=str, default=cleaned_folder,
                   help="Root folder of CGMacros_clean (contains CGMacros-XXX subfolders).")
    p.add_argument("--output-folder", type=str, default=output_folder,
                   help="Output folder for generated CSV/parquet files.")
    p.add_argument("--classes-txt", type=str, default=food101_class,
                   help="Food101 classes.txt path.")

    p.add_argument("--context-length", type=int, default=288, help="Context length (default: 288 = 24h at 5-min).")
    p.add_argument("--prediction-length", type=int, default=24, help="Prediction length (default: 24 = 2h at 5-min).")

    p.add_argument("--stride-train", type=int, default=1, help="Sliding window stride for train/val.")
    p.add_argument("--stride-test", type=int, default=12, help="Sliding window stride for test.")

    return p.parse_args()


# ---------------------------------------------------------------------
# 1) Image embedding code (category-supervised + nutrition-aligned)
# ---------------------------------------------------------------------

# ----------------------------
# Preprocess images
# ----------------------------
def build_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

# ----------------------------
# Load class names
# ----------------------------
def load_class_names(classes_txt: str):
    with open(classes_txt, "r") as f:
        return [ln.strip() for ln in f if ln.strip()]
    
# ----------------------------
# List all photo paths
# ----------------------------
def list_all_photos(root_dir: str):
    all_items = []
    for subject in sorted(os.listdir(root_dir)):
        subj_dir = os.path.join(root_dir, subject)
        photos_dir = os.path.join(subj_dir, "photos")
        if not os.path.isdir(photos_dir):
            continue
        for fname in sorted(os.listdir(photos_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                rel_path = os.path.join("photos", fname)
                full_path = os.path.join(photos_dir, fname)
                all_items.append((subject, full_path, rel_path))
    return all_items

# ----------------------------
# Normalize image path
# ----------------------------
def _norm_relpath(p: str) -> str:
    """
    Normalize any image path to: photos/<basename>.jpg (lowercase)
    """
    if not p:
        return ""
    p = p.strip().replace("\\", "/")
    base = os.path.basename(p)
    return f"photos/{base}".lower()

# ----------------------------
# Load metadata CSV
# ----------------------------
def load_metadata(csv_path: str):
    index = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base = os.path.basename(row["Image path"]).lower()
            index[base] = row
    return index

def load_metadata2(csv_path: str):
    idx = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = (
                row.get("Image path", "") 
                or row.get("Image Path", "")
                or row.get("image path", "")
            )
            key = _norm_relpath(k)
            if key:
                idx[key] = row
    return idx


# ----------------------------
# Build ConvNeXt Base Model
# ----------------------------
def _load_state_dict_flex(model, weight_path, device):
    state = torch.load(weight_path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']

    new_state = {}
    for k, v in state.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        new_state[k] = v
    model.load_state_dict(new_state, strict=True)
    return model

def build_model(num_classes: int, weight_path: str, device: str):
    model = models.convnext_base(weights=None)
    # replace last Linear to match num_classes
    for i in range(len(model.classifier) - 1, -1, -1):
        if isinstance(model.classifier[i], nn.Linear):
            in_features = model.classifier[i].in_features
            model.classifier[i] = nn.Linear(in_features, num_classes)
            break
    model = _load_state_dict_flex(model, weight_path, device)

    def extract(x):
        x_feat = model.features(x)
        x_feat = model.avgpool(x_feat)
        x_feat = model.classifier[0](x_feat)  # LayerNorm2d
        x_feat = model.classifier[1](x_feat)  # Flatten -> [B, D]
        logits = model.classifier[2](x_feat)
        return x_feat, logits

    model.extract = extract
    model.feature_dim = model.classifier[2].in_features  # or x_feat.shape[1] at runtime
    return model

# ----------------------------
# Get embeddings + Write CSV
# ----------------------------
@torch.no_grad()
def run_convnext_inference(
    root_dir: str,
    classes_txt: str,
    weight_path: str,
    output_csv: str,
    img_size: int = 224,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = build_transform(img_size)
    class_names = load_class_names(classes_txt)
    num_classes = len(class_names)

    model = build_model(num_classes=num_classes, weight_path=weight_path, device=device)
    model.to(device).eval()
    softmax = nn.Softmax(dim=1)

    subject_meta = {}  # subject → metadata index

    items = list_all_photos(root_dir)
    print(f"[Data] Found {len(items)} images across subjects.")

    for subject in sorted({s for s, _, _ in items}):
        subj_dir = os.path.join(root_dir, subject)
        csvs = [os.path.join(subj_dir, fn) for fn in os.listdir(subj_dir)
                if fn.endswith("images_only.csv")]
        if csvs:
            subject_meta[subject] = load_metadata(csvs[0])
        else:
            subject_meta[subject] = None


    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # header = ["subject", "image_path", "predicted_label"] + [f"feat_{i}" for i in range(1024)]
    header = [
        "subject",
        "ts_5m_round",
        "Image Path",
        "Meal Type",
        "Calories", "Carbs", "Protein", "Fat", "Fiber",
        "predicted_label",
    ] + [f"feat_{i}" for i in range(1024)]

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for subject, full_path, rel_path in tqdm(items, desc="Infer+Embed"):
            try:
                img = Image.open(full_path).convert("RGB")
            except Exception as e:
                print(f"[Warn] Failed to open image: {full_path} ({e})")
                continue

            x = transform(img).unsqueeze(0).to(device)

            x_feat, logits = model.extract(x)

            probs = softmax(logits)
            label = class_names[int(probs.argmax(dim=1).item())]
            vec = x_feat.squeeze(0).detach().cpu().numpy().astype(np.float32).tolist()

            meta = subject_meta.get(subject, None)
            base = os.path.basename(full_path).lower()

            if meta and base in meta:
                row = meta[base]
                ts_5m = row.get("ts_5m_round", "")
                meal_type = row.get("Meal Type", "")
                calories = row.get("Calories", "")
                carbs = row.get("Carbs", "")
                protein = row.get("Protein", "")
                fat = row.get("Fat", "")
                fiber = row.get("Fiber", "")
            else:
                ts_5m = meal_type = calories = carbs = protein = fat = fiber = ""

            writer.writerow([
                subject,
                ts_5m,
                rel_path,
                meal_type,
                calories, carbs, protein, fat, fiber,
                label,
            ] + vec)

    print(f"[Done] Saved wide CSV with features: {output_csv}")

def build_convnext_backbone():
    m = models.convnext_base(weights=None)

    def extract(x):
        z = m.features(x)
        z = m.avgpool(z)
        z = m.classifier[0](z)
        z = m.classifier[1](z)
        return z

    m.extract = extract
    return m


def load_aligned_weights_into_backbone(backbone, ckpt_path, device):
    torch.serialization.add_safe_globals([
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
    ])
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

    model_sd = backbone.state_dict()
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("reg_head."):
            continue
        if k in model_sd and model_sd[k].shape == v.shape:
            new_sd[k] = v

    model_sd.update(new_sd)
    backbone.load_state_dict(model_sd, strict=False)
    return backbone


class CGMDS(Dataset):
    def __init__(self, items, transform, meta_by_subject):
        self.items = items
        self.transform = transform
        self.meta_by_subject = meta_by_subject

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        subject, full_path, rel_path = self.items[idx]
        img = Image.open(full_path).convert("RGB")
        x = self.transform(img)

        meta = self.meta_by_subject.get(subject, None)
        rel_key = _norm_relpath(rel_path)
        row = meta.get(rel_key, None) if meta else None

        if row:
            ts_5m = row.get("ts_5m_round", "")
            meal_type = row.get("Meal Type", "")
            calories = row.get("Calories", "")
            carbs = row.get("Carbs", "")
            protein = row.get("Protein", "")
            fat = row.get("Fat", "")
            fiber = row.get("Fiber", "")
        else:
            ts_5m = meal_type = calories = carbs = protein = fat = fiber = ""

        return subject, ts_5m, rel_path, meal_type, calories, carbs, protein, fat, fiber, x


@torch.no_grad()
def embed_cgmacros_images_to_csv(
    *,
    cleaned_folder: str,
    out_csv: str,
    aligned_ckpt: str,
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    device: str | None = None,
    pin_memory: bool | None = None,
    feat_dim: int = 1024,
    use_amp: bool | None = None,
    empty_cache_each_batch: bool = False,
    strict_empty_items: bool = True,
) -> str:
    """
    Embed CGMacros photos with a ConvNeXt-Base backbone and write a wide CSV.

    The output CSV schema:
      subject, ts_5m_round, Image Path, Meal Type, Calories, Carbs, Protein, Fat, Fiber, predicted_label, feat_0..feat_{feat_dim-1}

    Notes
    -----
    - predicted_label column is left empty (""), consistent with your current pipeline.
    - Metadata is loaded per subject from {subject}/{subject}_images_only.csv if present.
    - AMP is enabled by default when device is CUDA unless use_amp is explicitly specified.
    """
    # --------- resolve device / flags ---------
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if pin_memory is None:
        pin_memory = (device == "cuda")

    if use_amp is None:
        use_amp = (device == "cuda")

    # --------- list items ---------
    items = list_all_photos(cleaned_folder)
    if strict_empty_items and len(items) == 0:
        raise ValueError(f"No photos found under: {cleaned_folder}")

    # --------- load metadata per subject ---------
    meta_by_subject: dict[str, dict] = {}
    subjects = sorted({s for s, _, _ in items})
    for subject in subjects:
        subj_dir = os.path.join(cleaned_folder, subject)
        csv_name = f"{subject}_images_only.csv"
        csv_path = os.path.join(subj_dir, csv_name)
        meta_by_subject[subject] = load_metadata2(csv_path) if os.path.exists(csv_path) else {}

    # --------- dataloader ---------
    transform = build_transform(img_size)

    dl = DataLoader(
        CGMDS(items, transform, meta_by_subject),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # --------- model ---------
    model = build_convnext_backbone()
    model = load_aligned_weights_into_backbone(model, aligned_ckpt, device)
    model.to(device).eval()

    # --------- output ---------
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    header = [
        "subject",
        "ts_5m_round",
        "Image Path",
        "Meal Type",
        "Calories", "Carbs", "Protein", "Fat", "Fiber",
        "predicted_label",
    ] + [f"feat_{i}" for i in range(feat_dim)]

    # torch.amp.autocast works for cuda; for cpu it’s basically disabled by enabled=False
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)

        for batch in tqdm(dl, desc="Embed CGMacros"):
            subject, ts_5m, rel_path, meal_type, calories, carbs, protein, fat, fiber, xb = batch

            xb = xb.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                feats = model.extract(xb)

            feats = feats.detach().cpu().numpy().astype(np.float32)

            for i in range(feats.shape[0]):
                w.writerow([
                    subject[i],
                    ts_5m[i],
                    rel_path[i],
                    meal_type[i],
                    calories[i], carbs[i], protein[i], fat[i], fiber[i],
                    "",
                ] + feats[i].tolist())

            if empty_cache_each_batch and device == "cuda":
                torch.cuda.empty_cache()

    print(out_csv)
    return out_csv


# ---------------------------------------------------------------------
# 2) Helper for UMAP reduction (1024 -> 8 dims)
# ---------------------------------------------------------------------

def reduce_features_umap_inplace(csv_path: str, out_dim: int = 8, random_state: int = 42) -> None:
    """Read CSV with feat_* columns, replace them with feat_0..feat_{out_dim-1} via UMAP."""
    reducer = umap.UMAP(
        n_components=out_dim,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=random_state
    )

    df = pd.read_csv(csv_path)
    feat_cols = [c for c in df.columns if re.fullmatch(r"feat_\d+", str(c))]
    if not feat_cols:
        raise ValueError(f"No feat_* columns found in {csv_path}")

    X = df.loc[:, feat_cols].to_numpy()
    X_emb = reducer.fit_transform(X)

    df = df.drop(columns=feat_cols)
    for i in range(out_dim):
        df[f"feat_{i}"] = X_emb[:, i]

    df.to_csv(csv_path, index=False)


# ---------------------------------------------------------------------
# 3) Dataset generation (wide sliding windows + merge modalities)
# ---------------------------------------------------------------------

# --- original config variables ---
Timestamp_col = "Timestamp"
glucose_col = "Dexcom GL"
segment_id_col = "segment"

stride_length_train = 1
stride_length_test = 12

data_path = cleaned_folder + "/CGMacros_gl_hr_5min_long.csv"
image_feat_path_CategoryLabel = output_folder + "/Category_supervised.csv"
image_feat_path_NutritionAligned = output_folder + "/Nutrition_aligned.csv"
demo_path = cleaned_folder + "/bio.csv"
out_dir = output_folder

def _resolve_paths(cleaned_folder: str, output_folder: str) -> dict:
    cleaned_folder = cleaned_folder.rstrip("/").rstrip("\\")
    output_folder = output_folder.rstrip("/").rstrip("\\")
    return {
        "data_path": os.path.join(cleaned_folder, "CGMacros_gl_hr_5min_long.csv"),
        "demo_path": os.path.join(cleaned_folder, "bio.csv"),
        "image_feat_path_CategoryLabel": os.path.join(output_folder, "Category_supervised.csv"),
        "image_feat_path_NutritionAligned": os.path.join(output_folder, "Nutrition_aligned.csv"),
        "out_dir": output_folder,
    }

if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# == Use sliding windows to create dataset splits ==
def create_dataset_for_split(
    data,
    split_name,
    context_length,
    prediction_length,
    Time_col=Timestamp_col,
    timeseries_col=glucose_col,
    segment_col=segment_id_col,
):
    data_split = data[data["Set"] == split_name].copy()
    
    if split_name == "test":
        stride_length = stride_length_test
    else:
        stride_length = stride_length_train

    all_ts = {
        id_val: group.sort_values(Time_col)[[Time_col, timeseries_col]]
        for id_val, group in data_split.groupby(segment_col)
    }

    rows = []

    for id_val, ts_df in all_ts.items():
        total = len(ts_df)
        start = 288 - context_length
        step = stride_length

        while start + context_length + prediction_length <= total:
            chunk = ts_df.iloc[start : start + context_length + prediction_length]

            # Anchor timestamp
            anchor_ts = chunk.iloc[context_length - 1][Time_col]

            # history: chunk[:context_length]
            hist_vals = chunk.iloc[:context_length][timeseries_col].to_list()

            # future
            fut_vals = (
                chunk.iloc[context_length : context_length + prediction_length][timeseries_col]
                .to_list()
            )

            row = [id_val, anchor_ts] + hist_vals + fut_vals
            rows.append(row)
            start += step

    # === History_288 → History_1 ===
    history_cols = [f"History_{i}" for i in range(context_length, 0, -1)]   # 288,287,...,1
    future_cols  = [f"Future_{i}"  for i in range(1, prediction_length + 1)]

    columns = ["subject", Time_col] + history_cols + future_cols

    wide_df = pd.DataFrame(rows, columns=columns)
    wide_df["subject"] = wide_df["subject"].astype(str).str.split("_").str[0]
    return wide_df

# == Create meal time focused dataset ==
def create_meal_slices(
    data,
    split_name="test",
    context_length=288,
    prediction_length=24,
    Time_col=Timestamp_col,
    timeseries_col=glucose_col,
    segment_col=segment_id_col,
    meal_flag_col="if_meal"
):

    if meal_flag_col not in data.columns:
        raise KeyError(f"Missing meal flag column: {meal_flag_col}")
    if "Set" not in data.columns:
        raise KeyError("Missing column 'Set'.")

    use_mask = data["Set"].isin([split_name, "val"])
    data_sub = data.loc[use_mask].copy()

    grouped = {
        sid: g.sort_values(Time_col).reset_index(drop=True)
        for sid, g in data_sub.groupby(segment_col, dropna=False)
    }

    rows = []

    for sid, g in grouped.items():
        n = len(g)
        anchor_idxs = g.index[(g["Set"] == split_name) & (g[meal_flag_col] == 1)].tolist()

        for k in anchor_idxs:
            start_idx = k - (context_length - 1)
            end_idx   = k + prediction_length

            if start_idx < 0:
                continue
            if end_idx >= n:
                continue

            chunk = g.iloc[start_idx : end_idx + 1][[Time_col, timeseries_col]]

            anchor_ts = chunk.iloc[context_length - 1][Time_col]

            hist_vals = chunk.iloc[:context_length][timeseries_col].to_list()
            fut_vals = chunk.iloc[context_length : context_length + prediction_length][timeseries_col].to_list()

            row = [sid, anchor_ts] + hist_vals + fut_vals
            rows.append(row)

    # === History_288 → History_1 ===
    history_cols = [f"History_{i}" for i in range(context_length, 0, -1)]
    future_cols  = [f"Future_{i}"  for i in range(1, prediction_length + 1)]

    columns = ["subject", Time_col] + history_cols + future_cols

    wide_df = pd.DataFrame(rows, columns=columns)
    wide_df["subject"] = wide_df["subject"].astype(str).str.split("_").str[0]

    return wide_df

def build_analysis_parquets(
    *,
    cleaned_folder: str,
    output_folder: str,
    context_length: int,
    prediction_length: int,
    stride_length_train_: int,
    stride_length_test_: int,
    logger: logging.Logger,
) -> None:
    """Generate train and test parquets for CategoryLabel and NutritionAligned."""
    global stride_length_train, stride_length_test
    stride_length_train = stride_length_train_
    stride_length_test = stride_length_test_

    paths = _resolve_paths(cleaned_folder, output_folder)
    global data_path, image_feat_path_CategoryLabel, image_feat_path_NutritionAligned, demo_path, out_dir
    data_path = paths["data_path"]
    image_feat_path_CategoryLabel = paths["image_feat_path_CategoryLabel"]
    image_feat_path_NutritionAligned = paths["image_feat_path_NutritionAligned"]
    demo_path = paths["demo_path"]
    out_dir = paths["out_dir"]

    os.makedirs(out_dir, exist_ok=True)

    data = pd.read_csv(data_path)
    image_features_CategoryLabel = pd.read_csv(image_feat_path_CategoryLabel)
    image_features_NutritionAligned = pd.read_csv(image_feat_path_NutritionAligned)
    demo = pd.read_csv(demo_path)
    demo = demo[["subject", "Age", "Gender", "BMI", "A1c PDL (Lab)", "Triglycerides", "HDL"]]
    demo["subject"] = demo["subject"].apply(lambda x: f"CGMacros-{x:03d}")
    demo["Gender_Male"] = demo["Gender"].apply(lambda x: 1 if x == "M" else 0)
    demo = demo.rename(columns={"A1c PDL (Lab)": "A1c"})
    demo["DM_type"] = pd.Series(pd.NA, index=demo.index, dtype="string")
    demo.loc[demo["A1c"] < 5.7, "DM_type"] = "No_diabetes"
    demo.loc[(demo["A1c"] >= 5.7) & (demo["A1c"] <= 6.4), "DM_type"] = "Pre_diabetes"
    demo.loc[demo["A1c"] > 6.4, "DM_type"] = "T2D"

    idx = (
            image_features_CategoryLabel
            .groupby(["subject", "ts_5m_round"])["Calories"]
            .idxmax()
    )
    image_features_CategoryLabel = image_features_CategoryLabel.loc[idx].reset_index(drop=True)

    ## Data set for training process
    sliced_train = create_dataset_for_split(
        data=data,
        split_name="train",
        context_length=context_length,
        prediction_length=prediction_length,
        Time_col=Timestamp_col,
        timeseries_col=glucose_col,
        segment_col=segment_id_col
    )
    sliced_train["Set"] = "train"

    sliced_val = create_dataset_for_split(
        data=data,
        split_name="val",
        context_length=context_length,
        prediction_length=prediction_length,
        Time_col=Timestamp_col,
        timeseries_col=glucose_col,
        segment_col=segment_id_col
    )
    sliced_val["Set"] = "val"

    concat_df = pd.concat([sliced_train, sliced_val], axis=0).reset_index(drop=True)
    meal_time = image_features_CategoryLabel[["subject", "ts_5m_round"]].copy()

    concat_df["subject"] = concat_df["subject"].astype(str)
    meal_time["subject"] = meal_time["subject"].astype(str)

    concat_df[Timestamp_col] = pd.to_datetime(concat_df[Timestamp_col])
    meal_time["ts_5m_round"] = pd.to_datetime(meal_time["ts_5m_round"])

    concat_df = concat_df.dropna(subset=[Timestamp_col]).copy()
    meal_time = meal_time.dropna(subset=["ts_5m_round"]).copy()

    merged_list = []

    for sub, left_grp in tqdm(concat_df.groupby("subject"), desc="merging by subject"):
        left_grp = left_grp.sort_values(Timestamp_col).copy()

        right_grp = meal_time[meal_time["subject"] == sub].copy()
        if right_grp.empty:
            left_grp["ts_5m_round"] = pd.NaT
            merged_list.append(left_grp)
            continue

        right_grp = right_grp.sort_values("ts_5m_round")

        merged_sub = pd.merge_asof(
            left_grp,
            right_grp[["ts_5m_round"]],
            left_on=Timestamp_col,
            right_on="ts_5m_round",
            direction="backward",
        )
        merged_list.append(merged_sub)

    concat_df_matched = pd.concat(merged_list, ignore_index=True)
    concat_df_matched["time_since_meal"] = (concat_df_matched[Timestamp_col] - concat_df_matched["ts_5m_round"]).dt.total_seconds() / 3600
    concat_df_matched["time_since_meal"] = np.where(
        concat_df_matched["time_since_meal"] >= 12,
        12,
        concat_df_matched["time_since_meal"]
    )


    image_features_CategoryLabel["ts_5m_round"] = pd.to_datetime(image_features_CategoryLabel["ts_5m_round"])
    image_features_NutritionAligned["ts_5m_round"] = pd.to_datetime(image_features_NutritionAligned["ts_5m_round"])

    final_df = pd.merge(
        concat_df_matched,
        demo,
        left_on="subject",
        right_on="subject",
        how="left"
    )

    final_df_CategoryLabel = pd.merge(
        final_df,
        image_features_CategoryLabel,
        left_on=["subject", "ts_5m_round"],
        right_on=["subject", "ts_5m_round"],
        how="left"
    )
    final_df_NutritionAligned = pd.merge(
        final_df,
        image_features_NutritionAligned,
        left_on=["subject", "ts_5m_round"],
        right_on=["subject", "ts_5m_round"],
        how="left"
    )

    write_path_CategoryLabel = os.path.join(out_dir, "CategoryLabel_dataset_train.parquet")
    final_df_CategoryLabel.to_parquet(write_path_CategoryLabel, index=False)
    write_path_NutritionAligned = os.path.join(out_dir, "NutritionAligned_dataset_train.parquet")
    final_df_NutritionAligned.to_parquet(write_path_NutritionAligned, index=False)
    print(f"Multimodality dataset saved to {write_path_CategoryLabel} and {write_path_NutritionAligned}")

    ## Data set for testing process (including overall test and meal test)
    sliced_test = create_dataset_for_split(
        data=data,
        split_name="test",
        context_length=context_length,
        prediction_length=prediction_length,
        Time_col=Timestamp_col,
        timeseries_col=glucose_col,
        segment_col=segment_id_col
    )
    sliced_test["Set"] = "test"

    meal_time["if_meal"] = 1
    data[Timestamp_col] = pd.to_datetime(data[Timestamp_col])
    data = pd.merge(data, meal_time,
                    left_on=["subject", Timestamp_col], right_on=["subject", "ts_5m_round"],
                    how="left")
    data["if_meal"] = data["if_meal"].fillna(0)

    sliced_meal_test = create_meal_slices(
        data=data,
        split_name="test",
        context_length=context_length,
        prediction_length=prediction_length,
        Time_col=Timestamp_col,
        timeseries_col=glucose_col,
        segment_col=segment_id_col,
        meal_flag_col="if_meal"
    )
    sliced_meal_test["Set"] = "meal_test"
    final_test_df = pd.concat([sliced_test, sliced_meal_test], axis=0).reset_index(drop=True)
    final_test_df["subject"] = final_test_df["subject"].astype(str)
    final_test_df[Timestamp_col] = pd.to_datetime(final_test_df[Timestamp_col])

    merged_list = []

    for sub, left_grp in tqdm(final_test_df.groupby("subject"), desc="merging test by subject"):
        left_grp = left_grp.sort_values(Timestamp_col).copy()

        right_grp = meal_time[meal_time["subject"] == sub].copy()
        if right_grp.empty:
            left_grp["ts_5m_round"] = pd.NaT
            merged_list.append(left_grp)
            continue

        right_grp = right_grp.sort_values("ts_5m_round")

        merged_sub = pd.merge_asof(
            left_grp,
            right_grp[["ts_5m_round"]],
            left_on=Timestamp_col,
            right_on="ts_5m_round",
            direction="backward",
        )
        merged_list.append(merged_sub)

    final_test_df_matched = pd.concat(merged_list, ignore_index=True)
    final_test_df_matched["time_since_meal"] = (final_test_df_matched[Timestamp_col] - final_test_df_matched["ts_5m_round"]).dt.total_seconds() / 3600
    final_test_df_matched["time_since_meal"] = np.where(
        final_test_df_matched["time_since_meal"] >= 12,
        12,
        final_test_df_matched["time_since_meal"]
    )

    final_test_df_matched = pd.merge(
        final_test_df_matched,
        demo,
        left_on="subject",
        right_on="subject",
        how="left"
    )

    final_test_df_matched_CategoryLabel = pd.merge(
        final_test_df_matched,
        image_features_CategoryLabel,
        left_on=["subject", "ts_5m_round"],
        right_on=["subject", "ts_5m_round"],
        how="left"
    )

    final_test_df_matched_NutritionAligned = pd.merge(
        final_test_df_matched,
        image_features_NutritionAligned,
        left_on=["subject", "ts_5m_round"],
        right_on=["subject", "ts_5m_round"],
        how="left"
    )
    write_path_test_CategoryLabel = os.path.join(out_dir, "CategoryLabel_dataset_test.parquet")
    final_test_df_matched_CategoryLabel.to_parquet(write_path_test_CategoryLabel, index=False)
    write_path_test_NutritionAligned = os.path.join(out_dir, "NutritionAligned_dataset_test.parquet")
    final_test_df_matched_NutritionAligned.to_parquet(write_path_test_NutritionAligned, index=False)
    print(f"Multimodality test dataset saved to {write_path_test_CategoryLabel} and {write_path_test_NutritionAligned}")

    logger.info(f"Saved parquets under: {out_dir}")


# ---------------------------------------------------------------------
# 4) Chronos-Bolt embeddings
# ---------------------------------------------------------------------

# --- original path constants (will be set at runtime) ---
DATA_FILE_CategoryLabel = os.path.join(out_dir, "CategoryLabel_dataset_train.parquet")
TEST_DATA_FILE_CategoryLabel = os.path.join(out_dir, "CategoryLabel_dataset_test.parquet")
DATA_FILE_NutritionAligned = os.path.join(out_dir, "NutritionAligned_dataset_train.parquet")
TEST_DATA_FILE_NutritionAligned = os.path.join(out_dir, "NutritionAligned_dataset_test.parquet")
# MODEL_DIR is set at runtime inside run_chronos_embedding_pipeline()
MODEL_DIR = None

Timestamp_col = "Timestamp"

# -----------------------------
# 1. Functions for Chronos-Bolt embedding extraction
# -----------------------------

def get_bolt_model_from_predictor(predictor):
    model_name = predictor.model_best
    chronos_model: ChronosModel = predictor._trainer.load_model(model_name)
    bolt_pipeline = chronos_model.model_pipeline  # ChronosBoltPipeline
    bolt_model = bolt_pipeline.model              # ChronosBoltModelForForecasting
    return bolt_model

#-----------------------------
# 2. Bolt Encoder
#-----------------------------

def bolt_encode_context(bolt_model, context_tensor: torch.Tensor, pool: str = "last"):

    bolt_model.eval()

    device = bolt_model.device
    model_dtype = bolt_model.dtype

    context = context_tensor.to(device=device, dtype=torch.float32)

    mask = torch.logical_not(torch.isnan(context))

    max_len = bolt_model.chronos_config.context_length
    if context.shape[-1] > max_len:
        context = context[..., -max_len:]
        mask = mask[..., -max_len:]

    # -------------------------
    # 1) instance_norm
    # -------------------------
    context_norm, loc_scale = bolt_model.instance_norm(context)  # context_norm: [B, L]

    context_norm = context_norm.to(model_dtype)
    mask_float = mask.to(context_norm.dtype)

    # -------------------------
    # 2) patching
    # -------------------------
    # patched_context: [B, N_patch, patch_size]
    patched_context = bolt_model.patch(context_norm)
    patched_mask = bolt_model.patch(mask_float)

    patched_mask = torch.nan_to_num(patched_mask, nan=0.0)

    patched_context = patched_context.masked_fill(patched_mask <= 0, 0.0)

    # -------------------------
    # 3) concat mask
    # -------------------------
    patched_context = torch.cat([patched_context, patched_mask], dim=-1)

    attention_mask = (patched_mask.sum(dim=-1) > 0)  # bool

    # -------------------------
    # 4) patch embedding
    # -------------------------
    input_embeds = bolt_model.input_patch_embedding(patched_context)  # [B, N_patch, d_model]

    # -------------------------
    # 5) reg token
    # -------------------------
    if getattr(bolt_model.chronos_config, "use_reg_token", False):
        batch_size = input_embeds.shape[0]

        reg_ids = torch.full(
            (batch_size, 1),
            bolt_model.config.reg_token_id,
            device=input_embeds.device,
            dtype=torch.long,
        )
        reg_embeds = bolt_model.shared(reg_ids)  # [B, 1, d_model]

        input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)

        reg_mask = torch.ones(
            (batch_size, 1),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        attention_mask = torch.cat([attention_mask, reg_mask.bool()], dim=-1)

    # -------------------------
    # 6) encoder (T5)
    # -------------------------
    encoder_outputs = bolt_model.encoder(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
    )
    hidden_states = encoder_outputs[0]  # [B, L_enc, d_model]

    # -------------------------
    # 7) pooling
    # -------------------------
    if pool == "last":
        emb = hidden_states[:, -1, :]
    elif pool == "mean":
        emb = hidden_states.mean(dim=1)
    else:
        raise ValueError(f"Unknown pool='{pool}', use 'last' or 'mean'.")

    emb = emb.to(torch.float32).cpu()
    return emb, loc_scale

#-----------------------------
# 3. Get Bolt embeddings from wide DataFrame
#-----------------------------

def get_bolt_embeddings_from_wide(
    predictor,
    wide_df: pd.DataFrame,
    id_cols=("subject", "Timestamp", "Set"),
    prefix="History_",
    pool="last",
    batch_size=256,
    history_len: int | None = None,
):
    all_hist_cols = [c for c in wide_df.columns if c.startswith(prefix)]
    if not all_hist_cols:
        raise ValueError("Please check the prefix for time series columns. No columns found.")

    all_hist_idx = [int(c.split("_")[1]) for c in all_hist_cols]
    max_hist_idx = max(all_hist_idx)

    if history_len is None:
        use_len = max_hist_idx
    else:
        if history_len > max_hist_idx:
            raise ValueError(f"history_len={history_len} > max available index={max_hist_idx}")
        use_len = history_len

    ts_cols = []
    for i in range(use_len, 0, -1):
        col = f"{prefix}{i}"
        if col not in wide_df.columns:
            raise ValueError(f"Expected column '{col}' not found in wide_df.")
        ts_cols.append(col)

    bolt_model = get_bolt_model_from_predictor(predictor)

    all_embs = []
    all_locs = []
    all_scales = []

    for start in range(0, len(wide_df), batch_size):
        end = start + batch_size
        batch = wide_df.iloc[start:end]

        context_np = batch[ts_cols].to_numpy(dtype=np.float32)
        context_tensor = torch.from_numpy(context_np)

        with torch.no_grad():
            emb, loc_scale = bolt_encode_context(bolt_model, context_tensor, pool=pool)

        all_embs.append(emb.numpy())

        try:
            loc, scale = loc_scale
            all_locs.append(loc.detach().cpu().numpy())
            all_scales.append(scale.detach().cpu().numpy())
        except Exception:
            pass

    emb_np = np.vstack(all_embs)
    emb_cols = [f"ts_{i}" for i in range(emb_np.shape[1])]
    emb_df = pd.DataFrame(emb_np, columns=emb_cols, index=wide_df.index)

    if all_locs and all_scales and len(all_locs) == len(all_embs):
        loc_np = np.concatenate(all_locs)
        scale_np = np.concatenate(all_scales)
        emb_df["ts_loc"] = loc_np
        emb_df["ts_scale"] = scale_np

    keep_ids = [c for c in id_cols if c in wide_df.columns]
    result = pd.concat(
        [wide_df[keep_ids].reset_index(drop=True),
         emb_df.reset_index(drop=True)],
        axis=1,
    )
    return result

def run_pipeline(data_file, RESULT_PATH, setname="trainval"):
    data = pd.read_parquet(data_file)
    predictor = TimeSeriesPredictor.load(MODEL_DIR, require_version_match=False)

    embedding_df = get_bolt_embeddings_from_wide(
        predictor=predictor,
        wide_df=data,
        id_cols=("subject", "Timestamp", "Set"),
        prefix="History_",
        pool="last",
        history_len=context_length,
    )

    onehot = pd.get_dummies(data['Meal Type'], prefix='meal')

    rename_map = {
        'meal_Breakfast': 'meal_breakfast',
        'meal_Lunch': 'meal_lunch',
        'meal_Snack': 'meal_snack',
        'meal_Dinner': 'meal_dinner'
    }

    onehot = onehot.rename(columns=rename_map)[[
        'meal_breakfast',
        'meal_lunch',
        'meal_snack',
        'meal_dinner'
    ]]

    data = pd.concat([data, onehot], axis=1)

    fixed_cols = [
        'subject', 'Timestamp', 'Set', 'time_since_meal',
        'meal_breakfast', 'meal_lunch', 'meal_snack', 'meal_dinner',
        'Calories', 'Carbs', 'Protein', 'Fat', 'Fiber',
        'Age', 'BMI', 'A1c', 'Triglycerides', 'HDL', 'Gender_Male'
    ]

    feat_cols = [f"feat_{i}" for i in range(8)]
    future_cols = [f"Future_{i}" for i in range(1, 25)]

    all_cols = fixed_cols + feat_cols + future_cols

    sub_data = data[all_cols].copy()
    sub_data = sub_data.rename(columns=lambda c: re.sub(r"^Future_", "future_", c))

    embedding_df = embedding_df.merge(
        sub_data,
        on=['subject', 'Timestamp', 'Set'],
        how='left'
    )

    embedding_df.to_parquet(
        RESULT_PATH,
        index=False,
    )

    print("Saving embeddings to:", RESULT_PATH)


def run_chronos_embedding_pipeline(
    *,
    ckpt_chronos_dir: str,
    out_dir: str,
    logger: logging.Logger,
) -> None:
    """Run Chronos-Bolt embedding extraction on both CategoryLabel and NutritionAligned datasets."""
    global MODEL_DIR
    MODEL_DIR = os.path.join(ckpt_chronos_dir, "Chronos_checkpoint")

    if os.name == "nt":
        pathlib.PosixPath = pathlib.WindowsPath

    run_pipeline(
        data_file=os.path.join(out_dir, "CategoryLabel_dataset_train.parquet"),
        RESULT_PATH=os.path.join(out_dir, "CategoryLabel_dataset_train.parquet"),
        setname="trainval",
    )
    run_pipeline(
        data_file=os.path.join(out_dir, "CategoryLabel_dataset_test.parquet"),
        RESULT_PATH=os.path.join(out_dir, "CategoryLabel_dataset_test.parquet"),
        setname="test",
    )
    run_pipeline(
        data_file=os.path.join(out_dir, "NutritionAligned_dataset_train.parquet"),
        RESULT_PATH=os.path.join(out_dir, "NutritionAligned_dataset_train.parquet"),
        setname="trainval",
    )
    run_pipeline(
        data_file=os.path.join(out_dir, "NutritionAligned_dataset_test.parquet"),
        RESULT_PATH=os.path.join(out_dir, "NutritionAligned_dataset_test.parquet"),
        setname="test",
    )

    logger.info("Chronos embedding pipeline finished.")


# ---------------------------------------------------------------------
# 5) Main
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cleaned_folder = args.cleaned_folder
    output_folder = args.output_folder
    classes_txt = args.classes_txt

    # Notebook globals used downstream
    globals()["cleaned_folder"] = cleaned_folder
    globals()["output_folder"] = output_folder
    globals()["food101_class"] = classes_txt
    globals()["output_image_only"] = os.path.join(output_folder, "Category_supervised.csv")
    globals()["output_image_nutrition"] = os.path.join(output_folder, "Nutrition_aligned.csv")
    globals()["context_length"] = args.context_length
    globals()["prediction_length"] = args.prediction_length

    logger = _setup_logger(Path(output_folder) / "CGMacros_GetAnalysisData.log")
    logger.info("=== CGMacros GetAnalysisData ===")
    logger.info(f"cleaned_folder={cleaned_folder}")
    logger.info(f"output_folder={output_folder}")
    logger.info(f"classes_txt={classes_txt}")

    # Force full pipeline (run all steps)
    run_download = True
    run_img = True
    run_umap_ = True
    run_ds = True
    run_chronos_ = True

    ckpt1 = ckpt2 = ckpt_chronos = None

    if run_download:
        logger.info("Downloading checkpoints from Hugging Face...")
        ckpt1 = hf_hub_download(
            repo_id="bowenzhangstats/ConvNeXT_food101",
            filename="ConvNeXT_food101.pth",
        )

        ckpt2 = hf_hub_download(
            repo_id="bowenzhangstats/ConvNeXT_food101",
            filename="ConvNeXT_food101_NutritionAligned.pt",
        )

        ckpt_chronos = snapshot_download(
            repo_id="bowenzhangstats/ConvNeXT_food101",
            ignore_patterns=["ConvNeXT*"],
            local_dir_use_symlinks=False
        )
        logger.info(f"Downloaded ckpt1={ckpt1}")
        logger.info(f"Downloaded ckpt2={ckpt2}")
        logger.info(f"Downloaded chronos snapshot dir={ckpt_chronos}")

    if run_img:
        if ckpt1 is None or ckpt2 is None:
            raise RuntimeError("Image embedding step requires successful checkpoint download.")
        logger.info("Running image embeddings...")
        run_convnext_inference(
            root_dir=cleaned_folder,
            classes_txt=classes_txt,
            weight_path=ckpt1,
            output_csv=globals()["output_image_only"],
            img_size=224,
        )
        embed_cgmacros_images_to_csv(
            cleaned_folder=cleaned_folder,
            out_csv=globals()["output_image_nutrition"],
            aligned_ckpt=ckpt2,
            img_size=224,
            batch_size=16,
            num_workers=0,
        )

    if run_umap_:
        logger.info("Running UMAP reduction (1024 -> 8 dims) on image feature CSVs...")
        reduce_features_umap_inplace(globals()["output_image_only"], out_dim=8)
        reduce_features_umap_inplace(globals()["output_image_nutrition"], out_dim=8)
        logger.info("UMAP reduction finished.")

    if run_ds:
        logger.info("Building analysis parquet datasets...")
        build_analysis_parquets(
            cleaned_folder=cleaned_folder,
            output_folder=output_folder,
            context_length=args.context_length,
            prediction_length=args.prediction_length,
            stride_length_train_=args.stride_train,
            stride_length_test_=args.stride_test,
            logger=logger,
        )

    if run_chronos_:
        if ckpt_chronos is None:
            raise RuntimeError("Chronos step requires successful checkpoint download.")
        logger.info("Running Chronos-Bolt embeddings...")
        run_chronos_embedding_pipeline(
            ckpt_chronos_dir=str(ckpt_chronos),
            out_dir=output_folder,
            logger=logger,
        )

    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
