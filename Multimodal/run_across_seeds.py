import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Any
from collections import defaultdict

import sys

import numpy as np
import pandas as pd
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.preprocessing import StandardScaler

from fusion_model import (
    FusionConfig,
    CgmFusionModel,
    create_dataloaders,
    train_one_epoch,
    evaluate,
)

HYPERPARAM_JSON_PATH = "./Multimodal/multimodal_hp.json"


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def _meal_label_from_col(col: str):
    c = col.lower()
    if "breakfast" in c:
        return "breakfast"
    if "lunch" in c:
        return "lunch"
    if "dinner" in c:
        return "dinner"
    if "snack" in c:
        return "snack"
    return None


def load_json_cfg(json_path: str) -> Dict[str, Any]:
    with open(json_path, "r") as f:
        return json.load(f)


def resolve_mlp_hparams(group_cfg: Dict[str, Any], data_cfg: Dict[str, Any]):
    mlp_depth_default = int(group_cfg.get("mlp_depth_default", group_cfg.get("mlp_depth", 0)))
    mlp_dropout_default = float(group_cfg.get("mlp_dropout_default", group_cfg.get("dropout", 0.2)))
    mlp_norm_default = str(group_cfg.get("mlp_norm_default", "none"))

    mlp_depth = int(data_cfg.get("mlp_depth", mlp_depth_default))
    mlp_dropout = float(data_cfg.get("mlp_dropout", mlp_dropout_default))
    mlp_norm = str(data_cfg.get("mlp_norm", mlp_norm_default))

    return mlp_depth, mlp_dropout, mlp_norm


def build_fusion_cfg_from_json(
    cfg_dict: Dict[str, Any],
    dataset,
    fusion_pooling: str,
    use_ts_in_fusion: bool,
    mlp_depth: int,
    mlp_dropout: float,
    mlp_norm: str,
) -> FusionConfig:
    want_use_time = bool(cfg_dict.get("use_time", False))
    want_use_meal_type = bool(cfg_dict.get("use_meal_type", False))
    want_use_image = bool(cfg_dict.get("use_image", False))
    want_use_nutrition = bool(cfg_dict.get("use_nutrition", False))
    want_use_demo = bool(cfg_dict.get("use_demo", False))
    want_use_biomarker = bool(cfg_dict.get("use_biomarker", False))

    safe_use_time = want_use_time and bool(getattr(dataset, "has_t_meal", False))
    safe_use_meal_type = want_use_meal_type and bool(getattr(dataset, "has_meal_type", False))
    safe_use_image = want_use_image and bool(getattr(dataset, "has_image", False))
    safe_use_nutrition = want_use_nutrition and bool(getattr(dataset, "has_nutrition", False))
    safe_use_demo = want_use_demo and bool(getattr(dataset, "has_demo", False))
    safe_use_biomarker = want_use_biomarker and bool(getattr(dataset, "has_biomarker", False))

    resolved_mlp_depth = int(mlp_depth)
    resolved_mlp_dropout = float(mlp_dropout)
    resolved_mlp_norm = str(mlp_norm).lower()

    ts_proj_dropout = float(cfg_dict.get("ts_proj_dropout", 0.1))
    modal_proj_dropout = float(cfg_dict.get("modal_proj_dropout", 0.2))

    return FusionConfig(
        use_time=safe_use_time,
        use_meal_type=safe_use_meal_type,
        use_image=safe_use_image,
        use_nutrition=safe_use_nutrition,
        use_demo=safe_use_demo,
        use_biomarker=safe_use_biomarker,
        ts_hidden=int(cfg_dict.get("ts_hidden", 128)),
        img_hidden=int(cfg_dict.get("img_hidden", 32)),
        nutrition_hidden=int(cfg_dict.get("nutrition_hidden", 32)),
        demo_hidden=int(cfg_dict.get("demo_hidden", 32)),
        biomarker_hidden=int(cfg_dict.get("biomarker_hidden", 32)),
        fusion_pooling=fusion_pooling,
        mlp_hidden=int(cfg_dict.get("mlp_hidden", 128)),
        mlp_depth=resolved_mlp_depth,
        dropout=resolved_mlp_dropout,
        mlp_norm=resolved_mlp_norm,
        use_residual=bool(cfg_dict.get("use_residual", True)),
        use_ts_in_fusion=bool(cfg_dict.get("use_ts_in_fusion", use_ts_in_fusion)),
        ts_proj_dropout=ts_proj_dropout,
        modal_proj_dropout=modal_proj_dropout,
    )


def evaluate_sam_seq_metrics(model, loader, device):
    model.eval()
    rmse_all = []
    mae_all = []

    with torch.no_grad():
        for batch in loader:
            ts = batch["ts"].to(device)

            ts_stat = batch.get("ts_stat", None)
            if isinstance(ts_stat, torch.Tensor):
                ts_stat = ts_stat.to(device)
            else:
                ts_stat = None

            t_meal = batch.get("t_meal", None)
            if isinstance(t_meal, torch.Tensor):
                t_meal = t_meal.to(device)

            meal_type = batch.get("meal_type", None)
            if isinstance(meal_type, torch.Tensor):
                meal_type = meal_type.to(device)

            img = batch.get("img", None)
            nut = batch.get("nut", None)
            demo = batch.get("demo", None)
            biomarker = batch.get("biomarker", None)

            if img is not None:
                img = img.to(device)
            if nut is not None:
                nut = nut.to(device)
            if demo is not None:
                demo = demo.to(device)
            if biomarker is not None:
                biomarker = biomarker.to(device)

            y = batch["y"].to(device)

            y_pred = model(
                ts,
                ts_stat=ts_stat,
                t_meal=t_meal,
                meal_type=meal_type,
                img=img,
                nutr=nut,
                demo=demo,
                biomarker=biomarker,
            )

            err = y_pred - y
            rmse_seq = err.pow(2).mean(dim=1).sqrt()
            mae_seq = err.abs().mean(dim=1)

            rmse_all.append(rmse_seq.detach().cpu())
            mae_all.append(mae_seq.detach().cpu())

    if len(rmse_all) == 0:
        return {
            "rmse_mean": float("nan"),
            "rmse_median": float("nan"),
            "mae_mean": float("nan"),
            "mae_median": float("nan"),
        }

    rmse_all = torch.cat(rmse_all, dim=0)
    mae_all = torch.cat(mae_all, dim=0)

    return {
        "rmse_mean": rmse_all.mean().item(),
        "rmse_median": rmse_all.median().item(),
        "mae_mean": mae_all.mean().item(),
        "mae_median": mae_all.median().item(),
    }


def evaluate_meal_group_metrics(model, loader, device, meal_cols):
    model.eval()

    mse_sums = defaultdict(float)
    mse_counts = defaultdict(int)
    rmse_lists = defaultdict(list)
    mae_lists = defaultdict(list)

    col_index_to_label = {}
    for i, col in enumerate(meal_cols):
        lab = _meal_label_from_col(col)
        if lab is not None:
            col_index_to_label[i] = lab

    with torch.no_grad():
        for batch in loader:
            ts = batch["ts"].to(device)
            y = batch["y"].to(device)

            ts_stat = batch.get("ts_stat", None)
            if isinstance(ts_stat, torch.Tensor):
                ts_stat = ts_stat.to(device)
            else:
                ts_stat = None

            t_meal = batch.get("t_meal", None)
            if isinstance(t_meal, torch.Tensor):
                t_meal = t_meal.to(device)

            meal_type = batch.get("meal_type", None)
            if isinstance(meal_type, torch.Tensor):
                meal_type = meal_type.to(device)

            img = batch.get("img", None)
            nut = batch.get("nut", None)
            demo = batch.get("demo", None)
            biomarker = batch.get("biomarker", None)

            if img is not None:
                img = img.to(device)
            if nut is not None:
                nut = nut.to(device)
            if demo is not None:
                demo = demo.to(device)
            if biomarker is not None:
                biomarker = biomarker.to(device)

            y_pred = model(
                ts,
                ts_stat=ts_stat,
                t_meal=t_meal,
                meal_type=meal_type,
                img=img,
                nutr=nut,
                demo=demo,
                biomarker=biomarker,
            )

            err = y_pred - y

            per_sample_mse = err.pow(2).mean(dim=1)
            per_sample_rmse = per_sample_mse.sqrt()
            per_sample_mae = err.abs().mean(dim=1)

            mse_sums["all_meal"] += per_sample_mse.detach().float().sum().item()
            mse_counts["all_meal"] += int(per_sample_mse.numel())
            rmse_lists["all_meal"].append(per_sample_rmse.detach().cpu())
            mae_lists["all_meal"].append(per_sample_mae.detach().cpu())

            if meal_type is None:
                continue

            meal_idx = meal_type.argmax(dim=1)
            valid = meal_type.sum(dim=1) > 0

            for i, label in col_index_to_label.items():
                mask = valid & (meal_idx == i)
                if mask.any():
                    mse_sums[label] += per_sample_mse[mask].detach().float().sum().item()
                    mse_counts[label] += int(per_sample_mse[mask].numel())
                    rmse_lists[label].append(per_sample_rmse[mask].detach().cpu())
                    mae_lists[label].append(per_sample_mae[mask].detach().cpu())

    out = {}

    def finalize_group(label: str):
        mse_key = f"meal_{label}_mse"
        rmse_mean_key = f"meal_{label}_rmse_mean"
        rmse_median_key = f"meal_{label}_rmse_median"
        mae_mean_key = f"meal_{label}_mae_mean"
        mae_median_key = f"meal_{label}_mae_median"

        if mse_counts.get(label, 0) > 0:
            out[mse_key] = mse_sums[label] / mse_counts[label]
        else:
            out[mse_key] = float("nan")

        if label in rmse_lists and len(rmse_lists[label]) > 0:
            rmse_all = torch.cat(rmse_lists[label], dim=0)
            mae_all = torch.cat(mae_lists[label], dim=0)
            out[rmse_mean_key] = rmse_all.mean().item()
            out[rmse_median_key] = rmse_all.median().item()
            out[mae_mean_key] = mae_all.mean().item()
            out[mae_median_key] = mae_all.median().item()
        else:
            out[rmse_mean_key] = float("nan")
            out[rmse_median_key] = float("nan")
            out[mae_mean_key] = float("nan")
            out[mae_median_key] = float("nan")

    finalize_group("all_meal")
    for lab in ["breakfast", "lunch", "dinner", "snack"]:
        finalize_group(lab)

    return out


def evaluate_all(model, test_loader, meal_loader, device, criterion, meal_cols):
    metrics = {}

    test_mse = evaluate(model, test_loader, criterion, device)
    metrics["test_mse"] = float(test_mse)

    test_sam = evaluate_sam_seq_metrics(model, test_loader, device)
    metrics["test_rmse_mean"] = float(test_sam["rmse_mean"])
    metrics["test_rmse_median"] = float(test_sam["rmse_median"])
    metrics["test_mae_mean"] = float(test_sam["mae_mean"])
    metrics["test_mae_median"] = float(test_sam["mae_median"])

    if meal_loader is not None:
        meal_metrics = evaluate_meal_group_metrics(model, meal_loader, device, meal_cols)
        metrics.update(meal_metrics)

    return metrics


def load_merge_and_normalize(out_dir: str, run_tag: str, train_val_parquet: str, test_parquet: str):
    os.makedirs(out_dir, exist_ok=True)

    df_tv = pd.read_parquet(train_val_parquet)
    df_test = pd.read_parquet(test_parquet)

    df_tv["Set"] = df_tv["Set"].astype(str).str.lower()
    df_test["Set"] = df_test["Set"].astype(str).str.lower()

    df = pd.concat([df_tv, df_test], ignore_index=True)

    idx_train = df[df["Set"] == "train"].index

    scale_cols = []

    nutr_cols = ["Calories", "Carbs", "Protein", "Fat", "Fiber"]
    scale_cols += [c for c in nutr_cols if c in df.columns]

    img_cols = [c for c in df.columns if c.startswith("feat_")]
    scale_cols += img_cols

    demo_cols = [c for c in df.columns if c in ["Age", "Gender_Male"]]
    scale_cols += demo_cols

    bio_cols = [c for c in df.columns if c in ["BMI", "A1c", "Triglycerides", "HDL"]]
    scale_cols += bio_cols

    scale_cols = list(dict.fromkeys(scale_cols))

    if len(scale_cols) > 0:
        scaler = StandardScaler()
        scaler.fit(df.loc[idx_train, scale_cols])
        df.loc[:, scale_cols] = scaler.transform(df.loc[:, scale_cols])

    norm_path = os.path.join(out_dir, f"{run_tag}_norm.parquet")
    df.to_parquet(norm_path, index=False)

    return norm_path


@dataclass
class RunConfig:
    group_key: str
    model_name: str
    seed: int
    run_multi_seed: bool

    train_val_parquet: str
    test_parquet: str
    output_dir: str

    fusion_pooling: str
    use_ts_in_fusion: bool

    mlp_depth: int
    mlp_dropout: float
    mlp_norm: str

    num_epochs: int
    early_stop_patience: int
    sched_factor: float
    sched_patience: int
    min_lr: float

    data_name: str
    data_cfg: Dict[str, Any]

    lr: float
    batch_size: int
    weight_decay: float


def run_one(cfg: RunConfig, device: torch.device) -> Dict[str, Any]:
    seed = int(cfg.seed)
    set_seed(seed)

    out_dir = str(cfg.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    run_tag = (
        f"{cfg.model_name}__{cfg.group_key}__{cfg.data_name}"
        f"__pool{cfg.fusion_pooling}"
        f"__mlpd{cfg.mlp_depth}_mlpdrop{cfg.mlp_dropout:g}_mlpnorm{cfg.mlp_norm}"
        f"__lr{cfg.lr:g}_bs{cfg.batch_size}_wd{cfg.weight_decay:g}"
        f"__seed{seed}"
    )
    print(f"[{run_tag}] Start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    norm_path = load_merge_and_normalize(
        out_dir=out_dir,
        run_tag=run_tag,
        train_val_parquet=cfg.train_val_parquet,
        test_parquet=cfg.test_parquet,
    )

    dataset, train_loader, val_loader, _ = create_dataloaders(
        norm_path,
        batch_size=cfg.batch_size,
    )

    set_labels = dataset.set_labels
    idx_test = [i for i, s in enumerate(set_labels) if str(s).lower() == "test"]
    idx_meal = [i for i, s in enumerate(set_labels) if str(s).lower() == "meal_test"]

    test_loader = DataLoader(Subset(dataset, idx_test), batch_size=cfg.batch_size, shuffle=False)

    meal_loader = None
    if len(idx_meal) > 0:
        meal_loader = DataLoader(Subset(dataset, idx_meal), batch_size=cfg.batch_size, shuffle=False)

    ts_dim = len(dataset.ts_seq_cols)
    img_dim = len(dataset.img_cols)
    nutri_dim = len(dataset.nut_cols)
    out_dim = len(dataset.future_cols)
    meal_type_dim = len(dataset.meal_type_cols)
    demo_dim = len(dataset.demo_cols)
    biomarker_dim = len(dataset.biomarker_cols)

    fusion_cfg = build_fusion_cfg_from_json(
        cfg_dict=cfg.data_cfg,
        dataset=dataset,
        fusion_pooling=cfg.fusion_pooling,
        use_ts_in_fusion=cfg.use_ts_in_fusion,
        mlp_depth=cfg.mlp_depth,
        mlp_dropout=cfg.mlp_dropout,
        mlp_norm=cfg.mlp_norm,
    )

    model = CgmFusionModel(
        ts_dim=ts_dim,
        img_dim=img_dim,
        out_dim=out_dim,
        meal_type_dim=meal_type_dim,
        nutri_dim=nutri_dim,
        demo_dim=demo_dim,
        biomarker_dim=biomarker_dim,
        cfg=fusion_cfg,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.sched_factor,
        patience=cfg.sched_patience,
        min_lr=cfg.min_lr,
    )

    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0

    history: List[Dict[str, float]] = []
    start_time = time.time()

    for epoch in range(1, cfg.num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, alpha = 0.0)
        val_loss = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if meal_loader is not None:
            epoch_meal = evaluate_meal_group_metrics(
                model=model,
                loader=meal_loader,
                device=device,
                meal_cols=dataset.meal_type_cols,
            )
        else:
            epoch_meal = {}

        history.append(
            {
                "epoch": float(epoch),
                "train_mse": safe_float(train_loss),
                "val_mse": safe_float(val_loss),
                "lr": safe_float(current_lr),
                "meal_all_meal_mse": safe_float(epoch_meal.get("meal_all_meal_mse", float("nan"))),
                "meal_breakfast_mse": safe_float(epoch_meal.get("meal_breakfast_mse", float("nan"))),
                "meal_lunch_mse": safe_float(epoch_meal.get("meal_lunch_mse", float("nan"))),
                "meal_dinner_mse": safe_float(epoch_meal.get("meal_dinner_mse", float("nan"))),
                "meal_snack_mse": safe_float(epoch_meal.get("meal_snack_mse", float("nan"))),
            }
        )

        print(
            f"[{run_tag}] Epoch {epoch:03d} "
            f"lr={current_lr:.2e} "
            f"train={train_loss:.6f} val={val_loss:.6f} "
            f"meal_all={epoch_meal.get('meal_all_meal_mse', float('nan')):.6f} "
            f"b={epoch_meal.get('meal_breakfast_mse', float('nan')):.6f} "
            f"l={epoch_meal.get('meal_lunch_mse', float('nan')):.6f} "
            f"d={epoch_meal.get('meal_dinner_mse', float('nan')):.6f} "
            f"s={epoch_meal.get('meal_snack_mse', float('nan')):.6f}"
        )

        if val_loss < best_val:
            best_val = float(val_loss)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= cfg.early_stop_patience:
            print(f"[{run_tag}] Early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    
    weibull_params_path = None
    weibull_k = float("nan")
    weibull_lam = float("nan")
    weibull_p_k = float("nan")
    weibull_p_lam = float("nan")

    if hasattr(model, "weibull_p_k") and hasattr(model, "weibull_p_lam"):
        import torch.nn.functional as F

        with torch.no_grad():
            weibull_p_k = float(model.weibull_p_k.detach().cpu().item())
            weibull_p_lam = float(model.weibull_p_lam.detach().cpu().item())

            k = 1.0 + F.softplus(model.weibull_p_k)
            lam = F.softplus(model.weibull_p_lam) + 1e-6

            weibull_k = float(k.detach().cpu().item())
            weibull_lam = float(lam.detach().cpu().item())

        weibull_params_path = os.path.join(out_dir, f"{run_tag}_weibull_params.json")
        with open(weibull_params_path, "w") as f:
            json.dump(
                {
                    "run_tag": run_tag,
                    "seed": seed,
                    "weibull_p_k": weibull_p_k,
                    "weibull_p_lam": weibull_p_lam,
                    "weibull_k": weibull_k,
                    "weibull_lam": weibull_lam,
                },
                f,
                indent=2,
            )

    metrics = evaluate_all(
        model=model,
        test_loader=test_loader,
        meal_loader=meal_loader,
        device=device,
        criterion=criterion,
        meal_cols=dataset.meal_type_cols,
    )

    hist_path = os.path.join(out_dir, f"{run_tag}_history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)

    model_path = os.path.join(out_dir, f"{run_tag}_best.pt")
    torch.save(model.state_dict(), model_path)

    elapsed_min = (time.time() - start_time) / 60.0
    print(f"[{run_tag}] End elapsed_min={elapsed_min:.2f}")

    return {
        "run_tag": run_tag,
        "group_key": cfg.group_key,
        "data_variant": cfg.data_name,
        "model_name": cfg.model_name,
        "seed": seed,
        "fusion_pooling": cfg.fusion_pooling,
        "mlp_depth": cfg.mlp_depth,
        "mlp_dropout": cfg.mlp_dropout,
        "ts_proj_dropout": float(getattr(fusion_cfg, "ts_proj_dropout", float("nan"))),
        "modal_proj_dropout": float(getattr(fusion_cfg, "modal_proj_dropout", float("nan"))),
        "mlp_norm": cfg.mlp_norm,
        "lr": cfg.lr,
        "batch_size": cfg.batch_size,
        "weight_decay": cfg.weight_decay,
        "best_val_mse": best_val,
        **metrics,
        "history_csv": hist_path,
        "model_pt": model_path,
        "output_dir": out_dir,
    }


def aggregate_results(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)

    numeric_cols = []
    for c in df.columns:
        if c in ["history_csv", "model_pt", "run_tag", "group_key", "model_name", "seed", "fusion_pooling", "mlp_norm", "output_dir", "data_variant"]:
            continue
        if df[c].dtype.kind in "if":
            numeric_cols.append(c)

    group_cols = [
        "group_key",
        "model_name",
        "data_variant",
        "fusion_pooling",
        "mlp_depth",
        "mlp_dropout",
        "ts_proj_dropout",
        "modal_proj_dropout",
        "mlp_norm",
        "lr",
        "batch_size",
        "weight_decay",
    ]
    agg = df.groupby(group_cols)[numeric_cols].agg(["mean", "std", "count"]).reset_index()

    new_cols = []
    for col in agg.columns:
        if isinstance(col, tuple):
            base, stat = col
            if stat == "":
                new_cols.append(base)
            else:
                new_cols.append(f"{base}_{stat}")
        else:
            new_cols.append(col)
    agg.columns = new_cols

    return df, agg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    json_cfg = load_json_cfg(HYPERPARAM_JSON_PATH)
    groups_cfg = json_cfg["groups"]

    total_start = time.time()
    print(f"[All Runs] Start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[All Runs] device={device}")

    all_rows: List[Dict[str, Any]] = []

    for group_key, group_cfg in groups_cfg.items():


        
        if "output_dir" not in group_cfg:
            raise ValueError(f"Group '{group_key}' missing 'output_dir' in json")

        out_dir = str(group_cfg["output_dir"])
        os.makedirs(out_dir, exist_ok=True)

        run_multi_seed = bool(group_cfg.get("run_multi_seed", True))
        seeds = list(group_cfg.get("seeds", [42]))
        if not run_multi_seed:
            seeds = [int(seeds[0])] if len(seeds) > 0 else [42]

        print(f"[Group] {group_key} out_dir={out_dir} seeds={seeds}")

        model_name = str(group_cfg["model_name"])
        train_val_parquet = str(group_cfg["train_val_parquet"])
        test_parquet = str(group_cfg["test_parquet"])
        fusion_pooling = str(group_cfg["fusion_pooling"])

        num_epochs = int(group_cfg["num_epochs"])
        early_stop_patience = int(group_cfg["early_stop_patience"])
        sched_factor = float(group_cfg["sched_factor"])
        sched_patience = int(group_cfg["sched_patience"])
        min_lr = float(group_cfg["min_lr"])
        use_ts_in_fusion = bool(group_cfg.get("use_ts_in_fusion", True))

        data_variants = group_cfg.get("data_variants", [])
        if len(data_variants) == 0:
            raise ValueError(f"Group '{group_key}' has empty data_variants")

        group_rows: List[Dict[str, Any]] = []

        for data_cfg in data_variants:
            if "name" not in data_cfg:
                raise ValueError(f"Group '{group_key}' has a data_variant missing 'name'")

            missing = [k for k in ["lr", "batch_size", "weight_decay"] if k not in data_cfg]
            if missing:
                raise ValueError(
                    f"Group '{group_key}' data_variant '{data_cfg.get('name','<no name>')}' missing {missing}"
                )

            lr = float(data_cfg["lr"])
            batch_size = int(data_cfg["batch_size"])
            weight_decay = float(data_cfg["weight_decay"])

            mlp_depth, mlp_dropout, mlp_norm = resolve_mlp_hparams(group_cfg, data_cfg)

            for seed in seeds:
                cfg = RunConfig(
                    group_key=group_key,
                    model_name=model_name,
                    seed=int(seed),
                    run_multi_seed=run_multi_seed,
                    train_val_parquet=train_val_parquet,
                    test_parquet=test_parquet,
                    output_dir=out_dir,
                    fusion_pooling=fusion_pooling,
                    use_ts_in_fusion=use_ts_in_fusion,
                    mlp_depth=mlp_depth,
                    mlp_dropout=mlp_dropout,
                    mlp_norm=mlp_norm,
                    num_epochs=num_epochs,
                    early_stop_patience=early_stop_patience,
                    sched_factor=sched_factor,
                    sched_patience=sched_patience,
                    min_lr=min_lr,
                    data_name=str(data_cfg["name"]),
                    data_cfg=data_cfg,
                    lr=lr,
                    batch_size=batch_size,
                    weight_decay=weight_decay,
                )

                row = run_one(cfg, device)
                group_rows.append(row)
                all_rows.append(row)

                pd.DataFrame(group_rows).to_csv(
                    os.path.join(out_dir, f"aaa_results_per_run_{group_key}.csv"),
                    index=False
                )

        _, group_summary = aggregate_results(group_rows)
        group_summary.to_csv(
            os.path.join(out_dir, f"aaa_results_summary_across_seeds_{group_key}.csv"),
            index=False
        )

    total_elapsed_hr = (time.time() - total_start) / 3600.0
    print(f"[All Runs] End elapsed_hr={total_elapsed_hr:.2f}")


if __name__ == "__main__":
    main()
