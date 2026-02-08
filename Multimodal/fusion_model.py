import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from dataclasses import dataclass
from typing import List, Tuple
import re


# =========================
# Config for data schema
# =========================
@dataclass(frozen=True)
class FusionSchema:
    ts_prefix: str = "ts_"
    ts_stat_cols: Tuple[str, ...] = ("ts_loc", "ts_scale")
    img_prefix: str = "feat_"
    future_prefix: str = "future_"
    meal_type_prefix: str = "meal_"
    time_since_meal_col: str = "time_since_meal"
    set_col: str = "Set"
    nut_cols: Tuple[str, ...] = ("Calories", "Carbs", "Protein", "Fat", "Fiber")
    demo_cols: Tuple[str, ...] = ("Age", "Gender_Male")
    biomarker_cols: Tuple[str, ...] = ("BMI", "A1c", "Triglycerides", "HDL")

    def cols_by_prefix(self, df: pd.DataFrame, prefix: str) -> List[str]:
        return [c for c in df.columns if c.startswith(prefix)]

    def required(self, df: pd.DataFrame, col: str):
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    def optional_subset(self, df: pd.DataFrame, cols: Tuple[str, ...]) -> List[str]:
        return [c for c in cols if c in df.columns]
    
    def ts_numeric_cols(self, df) -> List[str]:
        """
        ts_0, ts_1, ..., ts_255
        """
        pat = re.compile(rf"^{self.ts_prefix}\d+$")
        cols = [c for c in df.columns if pat.match(str(c))]
        cols.sort(key=lambda x: int(x[len(self.ts_prefix):]))
        return cols

    def ts_statistic_cols(self, df) -> List[str]:
        """
        ts_loc, ts_scale (explicit whitelist)
        """
        return [c for c in self.ts_stat_cols if c in df.columns]


# =========================
# Config for data & model
# =========================
@dataclass
class FusionConfig:
    use_time: bool = False
    use_meal_type: bool = False
    use_image: bool = False
    use_nutrition: bool = False
    use_demo: bool = False
    use_biomarker: bool = False

    ts_hidden: int = 128
    img_hidden: int = 32
    nutrition_hidden: int = 32
    demo_hidden: int = 32
    biomarker_hidden: int = 32

    fusion_pooling: str = "concat"  # "concat" or "modal_avg"

    mlp_hidden: int = 128
    mlp_depth: int = 2

    dropout: float = 0.2
    mlp_norm: str = "none"

    use_residual: bool = True
    use_ts_in_fusion: bool = True

    ts_proj_dropout: float = 0.1
    modal_proj_dropout: float = 0.2


# =========================
# Dataset
# =========================
class FusionDataset(Dataset):
    """
    Dataset for CGM fusion experiments.

    Required
      Set column with {train, val, test, meal_test}
      ts_* columns
      future_* columns

    Optional
      time_since_meal column
      meal_* columns
      feat_* columns
      nutrition columns as a full group (Calories, Carbs, Protein, Fat, Fiber)
      demo columns as any subset (Age, Gender_Male)
      biomarker columns as any subset (BMI, A1c, Triglycerides, HDL)

    Notes
      If time_since_meal exists but is entirely NaN, it will be treated as missing.
      If time_since_meal exists and has some NaN, NaN rows will be treated as missing per sample.
    """
    def __init__(self, parquet_path: str, schema: FusionSchema = FusionSchema()):
        df = pd.read_parquet(parquet_path)
        self.schema = schema

        schema.required(df, schema.set_col)

        self.set_labels = df[schema.set_col].astype(str).str.lower().values
        valid = {"train", "val", "test", "meal_test"}
        bad = set(self.set_labels) - valid
        if bad:
            raise ValueError(
                f"Invalid values in '{schema.set_col}': {sorted(bad)}. Expected {sorted(valid)}"
            )

        self.ts_seq_cols = schema.ts_numeric_cols(df)     # ts_0 ... ts_255
        self.ts_stat_cols = schema.ts_statistic_cols(df)  # ts_loc, ts_scale
        self.future_cols = schema.cols_by_prefix(df, schema.future_prefix)

        if len(self.ts_seq_cols) == 0:
            raise ValueError(f"No numeric TS columns found like '{schema.ts_prefix}<digits>'")
        if len(self.future_cols) == 0:
            raise ValueError(f"No future target columns found with prefix '{schema.future_prefix}'")

        self.img_cols = schema.cols_by_prefix(df, schema.img_prefix)
        self.meal_type_cols = schema.cols_by_prefix(df, schema.meal_type_prefix)

        nut_present = schema.optional_subset(df, schema.nut_cols)
        self.nut_cols = list(nut_present) if len(nut_present) == len(schema.nut_cols) else []
        self.demo_cols = list(schema.optional_subset(df, schema.demo_cols))
        self.biomarker_cols = list(schema.optional_subset(df, schema.biomarker_cols))

        self.ts_seq_np = df[self.ts_seq_cols].to_numpy(np.float32, copy=True)

        self.ts_stat_np = (
            df[self.ts_stat_cols].to_numpy(np.float32, copy=True)
            if len(self.ts_stat_cols) > 0
            else None
        )

        self.ts_seq_dim = self.ts_seq_np.shape[1]
        self.ts_stat_dim = self.ts_stat_np.shape[1] if self.ts_stat_np is not None else 0

        self.y_np = df[self.future_cols].to_numpy(dtype=np.float32, copy=True)

        self.t_meal_np = None
        self.has_t_meal = False
        if schema.time_since_meal_col in df.columns:
            t_meal = pd.to_numeric(df[schema.time_since_meal_col], errors="coerce").astype(np.float32)
            if not np.all(np.isnan(t_meal.to_numpy())):
                self.t_meal_np = t_meal.to_numpy(copy=True).reshape(-1, 1)
                self.has_t_meal = True

        self.meal_type_np = (
            df[self.meal_type_cols].to_numpy(dtype=np.float32, copy=True)
            if len(self.meal_type_cols)
            else None
        )
        self.img_np = (
            df[self.img_cols].to_numpy(dtype=np.float32, copy=True)
            if len(self.img_cols)
            else None
        )
        self.nut_np = (
            df[self.nut_cols].to_numpy(dtype=np.float32, copy=True)
            if len(self.nut_cols)
            else None
        )
        self.demo_np = (
            df[self.demo_cols].to_numpy(dtype=np.float32, copy=True)
            if len(self.demo_cols)
            else None
        )
        self.biomarker_np = (
            df[self.biomarker_cols].to_numpy(dtype=np.float32, copy=True)
            if len(self.biomarker_cols)
            else None
        )

        # self.ts_dim = int(self.ts_np.shape[1])
        self.out_dim = int(self.y_np.shape[1])

        self.meal_type_dim = int(self.meal_type_np.shape[1]) if self.meal_type_np is not None else 0
        self.img_dim = int(self.img_np.shape[1]) if self.img_np is not None else 0
        self.nutri_dim = int(self.nut_np.shape[1]) if self.nut_np is not None else 0
        self.demo_dim = int(self.demo_np.shape[1]) if self.demo_np is not None else 0
        self.biomarker_dim = int(self.biomarker_np.shape[1]) if self.biomarker_np is not None else 0

        self.has_meal_type = self.meal_type_dim > 0
        self.has_image = self.img_dim > 0
        self.has_nutrition = self.nutri_dim > 0
        self.has_demo = self.demo_dim > 0
        self.has_biomarker = self.biomarker_dim > 0

    def __len__(self):
        return int(self.y_np.shape[0])

    def __getitem__(self, idx: int):
        sample = {
            "ts": torch.from_numpy(self.ts_seq_np[idx]),
            "y": torch.from_numpy(self.y_np[idx]),
        }

        if self.t_meal_np is not None:
            t_meal = self.t_meal_np[idx]
            if not np.isnan(t_meal).any():
                sample["t_meal"] = torch.from_numpy(t_meal.astype(np.float32, copy=False))
        if len(self.ts_stat_cols) not in (0, 2):
            raise ValueError(f"Expect ts_stat_cols empty or (ts_loc, ts_scale), got {self.ts_stat_cols}")
        if self.ts_stat_np is not None:
            sample["ts_stat"] = torch.from_numpy(self.ts_stat_np[idx])
        if self.meal_type_np is not None:
            sample["meal_type"] = torch.from_numpy(self.meal_type_np[idx])
        if self.img_np is not None:
            sample["img"] = torch.from_numpy(self.img_np[idx])
        if self.nut_np is not None:
            sample["nut"] = torch.from_numpy(self.nut_np[idx])
        if self.demo_np is not None:
            sample["demo"] = torch.from_numpy(self.demo_np[idx])
        if self.biomarker_np is not None:
            sample["biomarker"] = torch.from_numpy(self.biomarker_np[idx])

        return sample


# =========================
# Fusion Model
# =========================
class CgmFusionModel(nn.Module):
    """
    Baseline path:
      y_base = base_head(ts_base_proj(ts))

    Fusion path:
      tokens = [ts_token? , img_token? , nutrition_token? , biomarker_token?]
      delta = head(pool(tokens))
      delta_scaled = gate(t_meal) * delta

    Output:
      if use_residual True -> y_hat = y_base + delta_scaled
      else -> y_hat = y_base
    """
    def __init__(
        self,
        ts_dim: int,
        img_dim: int,
        out_dim: int,
        meal_type_dim: int = 0,
        nutri_dim: int = 0,
        demo_dim: int = 0,
        biomarker_dim: int = 0,
        cfg: FusionConfig = FusionConfig(),
    ):
        super().__init__()
        self.cfg = cfg

        self.use_time = bool(cfg.use_time)
        self.use_meal_type = bool(cfg.use_meal_type) and (meal_type_dim > 0)
        self.use_image = bool(cfg.use_image) and (img_dim > 0)
        self.use_nutrition = bool(cfg.use_nutrition) and (nutri_dim > 0)
        self.use_demo = bool(cfg.use_demo) and (demo_dim > 0)
        self.use_biomarker = bool(cfg.use_biomarker) and (biomarker_dim > 0)
        self.use_ts_in_fusion = bool(cfg.use_ts_in_fusion)

        self.ts_input_dim = ts_dim
        if self.use_time:
            self.ts_input_dim += 1
        if self.use_meal_type:
            self.ts_input_dim += meal_type_dim
        if self.use_demo:
            self.ts_input_dim += demo_dim
        self.ts_proj = nn.Linear(self.ts_input_dim, cfg.ts_hidden)

        self.ts_proj = nn.Sequential(
            nn.Linear(self.ts_input_dim, cfg.ts_hidden),
            nn.Dropout(cfg.ts_proj_dropout),
        )

        self.ts_base_proj = nn.Linear(ts_dim, cfg.ts_hidden)
        self.base_head = nn.Linear(cfg.ts_hidden, out_dim)

        # Always keep only Weibull gate parameters
        self.weibull_p_k = nn.Parameter(torch.tensor(0.5))
        self.weibull_p_lam = nn.Parameter(torch.tensor(1.0))

        if self.use_image:
            self.img_input_dim = img_dim
            if self.use_time:
                self.img_input_dim += 1
            if self.use_meal_type:
                self.img_input_dim += meal_type_dim
            if self.use_demo:
                self.img_input_dim += demo_dim
            self.img_proj = nn.Sequential(
                nn.Linear(self.img_input_dim, cfg.img_hidden),
                nn.ReLU(),
                nn.Dropout(cfg.modal_proj_dropout),
            )
        else:
            self.img_proj = None

        if self.use_nutrition:
            self.nutrition_input_dim = nutri_dim
            if self.use_time:
                self.nutrition_input_dim += 1
            if self.use_meal_type:
                self.nutrition_input_dim += meal_type_dim
            if self.use_demo:
                self.nutrition_input_dim += demo_dim
            self.nutri_proj = nn.Sequential(
                nn.Linear(self.nutrition_input_dim, cfg.nutrition_hidden),
                nn.ReLU(),
                nn.Dropout(cfg.modal_proj_dropout),
            )
        else:
            self.nutri_proj = None

        if self.use_biomarker:
            self.biomarker_input_dim = biomarker_dim
            if self.use_time:
                self.biomarker_input_dim += 1
            if self.use_meal_type:
                self.biomarker_input_dim += meal_type_dim
            if self.use_demo:
                self.biomarker_input_dim += demo_dim
            self.biomarker_proj = nn.Sequential(
                nn.Linear(self.biomarker_input_dim, cfg.biomarker_hidden),
                nn.ReLU(),
                nn.Dropout(cfg.modal_proj_dropout),
            )
        else:
            self.biomarker_proj = None

        self.token_dim = cfg.ts_hidden

        self.img_to_token = nn.Linear(cfg.img_hidden, self.token_dim) if (self.img_proj is not None and cfg.img_hidden != self.token_dim) else None
        self.nutri_to_token = nn.Linear(cfg.nutrition_hidden, self.token_dim) if (self.nutri_proj is not None and cfg.nutrition_hidden != self.token_dim) else None
        self.biomarker_to_token = nn.Linear(cfg.biomarker_hidden, self.token_dim) if (self.biomarker_proj is not None and cfg.biomarker_hidden != self.token_dim) else None

        if cfg.fusion_pooling == "concat":
            num_tokens = 1  # ts token always included
            if self.use_image:
                num_tokens += 1
            if self.use_nutrition:
                num_tokens += 1
            if self.use_biomarker:
                num_tokens += 1
            head_in_dim = num_tokens * self.token_dim
        elif cfg.fusion_pooling == "modal_avg":
            head_in_dim = self.token_dim
        else:
            raise ValueError(f"Unknown fusion_pooling: {cfg.fusion_pooling}")
        

        mlp_layers = []
        in_dim = head_in_dim

        norm_name = str(getattr(cfg, "mlp_norm", "none")).lower()

        for _ in range(cfg.mlp_depth):
            mlp_layers.append(nn.Linear(in_dim, cfg.mlp_hidden))

            if norm_name == "layernorm":
                mlp_layers.append(nn.LayerNorm(cfg.mlp_hidden))
            elif norm_name == "batchnorm":
                mlp_layers.append(nn.BatchNorm1d(cfg.mlp_hidden))
            elif norm_name == "none":
                pass
            else:
                raise ValueError(f"Unknown mlp_norm: {norm_name}")

            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(cfg.dropout))

            in_dim = cfg.mlp_hidden

        mlp_layers.append(nn.Linear(in_dim, out_dim))
        self.head = nn.Sequential(*mlp_layers)


    def _gate_weibull_pdf(self, t_meal: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        t = t_meal.clamp(min=0.0)
        k = 1.0 + F.softplus(self.weibull_p_k)
        lam = F.softplus(self.weibull_p_lam) + eps
        z = (t / lam).clamp(min=eps)
        pdf = (k / lam) * (z ** (k - 1.0)) * torch.exp(-(z ** k))
        z_peak = ((k - 1.0) / k).clamp(min=eps) ** (1.0 / k)
        pdf_peak = (k / lam) * (z_peak ** (k - 1.0)) * torch.exp(-(z_peak ** k))
        gate = (pdf / (pdf_peak + eps)).clamp(min=0.0, max=1.0)
        return gate
    
    def _make_norm(norm_name: str, dim: int) -> nn.Module:
        n = (norm_name or "none").lower()
        if n == "layernorm":
            return nn.LayerNorm(dim)
        if n == "batchnorm":
            return nn.BatchNorm1d(dim)
        if n == "none":
            return nn.Identity()
        raise ValueError(f"Unknown mlp_norm: {norm_name}")


    def meal_gate(self, t_meal: torch.Tensor) -> torch.Tensor:
        
        t = t_meal
        if t.dim() == 1:
            t = t.view(-1, 1)
        t = torch.clamp(t.float(), min=0.0)

        eps = 10.0 / 60.0
        t_shift = t + eps

        gate = self._gate_weibull_pdf(t_shift)
        
        return gate

    def _build_tokens(self, ts, t_meal, meal_type, img, nutr, demo, biomarker):
        device = ts.device

        if t_meal is not None:
            t_meal = t_meal.to(device)
        if meal_type is not None:
            meal_type = meal_type.to(device)
        if img is not None:
            img = img.to(device)
        if nutr is not None:
            nutr = nutr.to(device)
        if demo is not None:
            demo = demo.to(device)
        if biomarker is not None:
            biomarker = biomarker.to(device)

        tokens = []

        parts = [ts]
        if self.use_time and t_meal is not None:
            parts.append(t_meal)
        if self.use_meal_type and meal_type is not None:
            parts.append(meal_type)
        if self.use_demo and demo is not None:
            parts.append(demo)
        ts_cat = torch.cat(parts, dim=-1)
        ts_h = self.ts_proj(ts_cat)
        tokens.append(ts_h.unsqueeze(1))

        if self.use_image and (img is not None) and (self.img_proj is not None):
            parts = [img]
            if self.use_time and t_meal is not None:
                parts.append(t_meal)
            if self.use_meal_type and meal_type is not None:
                parts.append(meal_type)
            if self.use_demo and demo is not None:
                parts.append(demo)
            img_cat = torch.cat(parts, dim=-1)
            img_h = self.img_proj(img_cat)
            if self.img_to_token is not None:
                img_h = self.img_to_token(img_h)
            tokens.append(img_h.unsqueeze(1))

        if self.use_nutrition and (nutr is not None) and (self.nutri_proj is not None):
            parts = [nutr]
            if self.use_time and t_meal is not None:
                parts.append(t_meal)
            if self.use_meal_type and meal_type is not None:
                parts.append(meal_type)
            if self.use_demo and demo is not None:
                parts.append(demo)
            nut_cat = torch.cat(parts, dim=-1)
            nut_h = self.nutri_proj(nut_cat)
            if self.nutri_to_token is not None:
                nut_h = self.nutri_to_token(nut_h)
            tokens.append(nut_h.unsqueeze(1))

        if self.use_biomarker and (biomarker is not None) and (self.biomarker_proj is not None):
            parts = [biomarker]
            if self.use_time and t_meal is not None:
                parts.append(t_meal)
            if self.use_meal_type and meal_type is not None:
                parts.append(meal_type)
            if self.use_demo and demo is not None:
                parts.append(demo)
            bio_cat = torch.cat(parts, dim=-1)
            bio_h = self.biomarker_proj(bio_cat)
            if self.biomarker_to_token is not None:
                bio_h = self.biomarker_to_token(bio_h)
            tokens.append(bio_h.unsqueeze(1))

        if len(tokens) == 0:
            return None
        return torch.cat(tokens, dim=1)

    def forward(self, ts, ts_stat=None, t_meal=None, meal_type=None, img=None, nutr=None, demo=None, biomarker=None):
        
        base_h = self.ts_base_proj(ts)
        y_base = self.base_head(base_h)

        tokens = self._build_tokens(ts, t_meal, meal_type, img, nutr, demo, biomarker)

        if tokens is None:
            delta = torch.zeros_like(y_base)
        else:
            if self.cfg.fusion_pooling == "concat":
                fused = tokens.reshape(tokens.size(0), -1)
            elif self.cfg.fusion_pooling == "modal_avg":
                fused = tokens.mean(dim=1)
            else:
                raise ValueError(f"Unknown fusion_pooling: {self.cfg.fusion_pooling}")
            delta = self.head(fused)
        
        # TODO

        #if t_meal is not None:
        #    gate = self.meal_gate(t_meal)
        #else:
        #    gate = delta.new_zeros(delta.size(0), 1)

        use_gate = bool(getattr(self.cfg, "use_time", False)) and (t_meal is not None)

        if use_gate:
            t = t_meal.to(delta.device).float()
            if t.dim() == 1:
                t = t.view(-1, 1)
            valid = torch.isfinite(t).all(dim=1, keepdim=True)

            gate = delta.new_ones(delta.size(0), 1)
            if valid.any():
                gate_valid = self.meal_gate(t[valid.squeeze(1)])
                gate[valid.squeeze(1)] = gate_valid
        else:
            gate = delta.new_ones(delta.size(0), 1)

        delta_scaled = gate * delta

        #  first combine in normalized space
        if self.cfg.use_residual:
            y_hat_norm = y_base + delta_scaled
        else:
            y_hat_norm = y_base

        #  then de-normalize using ts_loc/ts_scale
        if ts_stat is not None:
            # expect columns: [ts_loc, ts_scale]
            ts_loc = ts_stat[:, 0:1]
            ts_scale = ts_stat[:, 1:2].clamp_min(1e-6)  # avoid 0
            y_hat = y_hat_norm * ts_scale + ts_loc
            return y_hat

        return y_hat_norm


# =========================
# Helper: dataloaders
# =========================
def create_dataloaders(parquet_path: str, batch_size: int = 32, schema: FusionSchema = FusionSchema()):
    dataset = FusionDataset(parquet_path, schema=schema)

    set_labels = dataset.set_labels
    idx_train = [i for i, s in enumerate(set_labels) if s == "train"]
    idx_val = [i for i, s in enumerate(set_labels) if s == "val"]
    idx_test = [i for i, s in enumerate(set_labels) if s == "test"]

    if len(idx_train) == 0 or len(idx_val) == 0 or len(idx_test) == 0:
        raise ValueError(f"Empty split detected: train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    train_ds = Subset(dataset, idx_train)
    val_ds = Subset(dataset, idx_val)
    test_ds = Subset(dataset, idx_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"[Data] train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    return dataset, train_loader, val_loader, test_loader


# =========================
# Train / Eval functions
# =========================
def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    alpha: float = 0.0,
    tau: float = 2.0,
):
    model.train()
    running_loss = 0.0
    n_batches = 0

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
        else:
            t_meal = None

        meal_type = batch.get("meal_type", None)
        if isinstance(meal_type, torch.Tensor):
            meal_type = meal_type.to(device)
        else:
            meal_type = None

        img = batch.get("img", None)
        if isinstance(img, torch.Tensor):
            img = img.to(device)
        else:
            img = None

        nutr = batch.get("nut", None)
        if isinstance(nutr, torch.Tensor):
            nutr = nutr.to(device)
        else:
            nutr = None

        demo = batch.get("demo", None)
        if isinstance(demo, torch.Tensor):
            demo = demo.to(device)
        else:
            demo = None

        biomarker = batch.get("biomarker", None)
        if isinstance(biomarker, torch.Tensor):
            biomarker = biomarker.to(device)
        else:
            biomarker = None

        y_pred = model(
            ts,
            ts_stat=ts_stat,
            t_meal=t_meal,
            meal_type=meal_type,
            img=img,
            nutr=nutr,
            demo=demo,
            biomarker=biomarker,
        )

        per_sample_loss = (y_pred - y).pow(2).mean(dim=1)

        if t_meal is not None:
            t = t_meal.squeeze(-1)
            weights = 1.0 + alpha * torch.exp(-t / tau)
            loss = (weights * per_sample_loss).mean()
        else:
            loss = per_sample_loss.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item())
        n_batches += 1

    return running_loss / max(n_batches, 1)


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    n_batches = 0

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
            else:
                t_meal = None

            meal_type = batch.get("meal_type", None)
            if isinstance(meal_type, torch.Tensor):
                meal_type = meal_type.to(device)
            else:
                meal_type = None

            img = batch.get("img", None)
            if isinstance(img, torch.Tensor):
                img = img.to(device)
            else:
                img = None

            nutr = batch.get("nut", None)
            if isinstance(nutr, torch.Tensor):
                nutr = nutr.to(device)
            else:
                nutr = None

            demo = batch.get("demo", None)
            if isinstance(demo, torch.Tensor):
                demo = demo.to(device)
            else:
                demo = None

            biomarker = batch.get("biomarker", None)
            if isinstance(biomarker, torch.Tensor):
                biomarker = biomarker.to(device)
            else:
                biomarker = None

            y_pred = model(
                ts,
                ts_stat=ts_stat,
                t_meal=t_meal,
                meal_type=meal_type,
                img=img,
                nutr=nutr,
                demo=demo,
                biomarker=biomarker,
            )

            loss = criterion(y_pred, y)
            running_loss += float(loss.item())
            n_batches += 1

    return running_loss / max(n_batches, 1)