import shutil
import pandas as pd
import numpy as np
import os
import re

original_dir = "./Data/RawData/CGMacros_2025"
# original_dir = "C://UCLA_FSPH/PublicData/CGMacros_2025"
target_dir = "./Data/CGMacros_clean"

# Common possible timestamp column names
POSSIBLE_TS_COLS = ["Timestamp", "Time", "Datetime", "DateTime", "Local Time", "timestamp"]

# ======================== Copy Folder Function ========================
def duplicate_folder(src_path):
    """
    Duplicate a folder to the same directory with an automatic new name.
    If a duplicate already exists, notify the user instead of overwriting it.
    
    Parameters
    ----------
    src_path : str
        Path to the source folder.
    suffix : str, optional
        Suffix for the copied folder (default: "_copy").
        
    Returns
    -------
    str or None
        Path to the newly created duplicate folder, or None if duplicate exists.
    """
    if not os.path.isdir(src_path):
        raise ValueError(f"Source folder does not exist: {src_path}")

    base_dir = os.path.dirname(src_path)
    base_name = os.path.basename(src_path.rstrip("/\\"))
    dst_path = target_dir

    if os.path.exists(dst_path):
        print(f"⚠️  The folder '{dst_path}' already exists. "
              f"Please delete it if you wish to regenerate the copy.")
        return None

    shutil.copytree(src_path, dst_path)
    print(f"✅ Folder successfully copied to: {dst_path}")
    return dst_path

# ======================== Clean CGMacros Dataset Function ========================
def clean_cgmacros(csv_path, image_dir, ts_col=None):
    """
    Clean a CGMacros dataset and remove unused photo files.

    The cleaned dataset will overwrite the original CSV file (without writing an index column).

    Parameters
    ----------
    csv_path : str
        Path to the CSV file (e.g., './CGMacros_clean/CGMacros-001/CGMacros-001.csv').
    image_dir : str
        Directory containing the associated photos (e.g., './CGMacros_clean/CGMacros-001/photos/').
    ts_col : str or None
        Name of the timestamp column. If None, the function will try to infer it.

    Returns
    -------
    df : pandas.DataFrame
        The cleaned dataframe.
    """
    # ---------- 1) Read CSV without forcing an index ----------
    df = pd.read_csv(csv_path)

    # Drop auto-written index columns like 'Unnamed: 0' if present
    for c in list(df.columns):
        if str(c).startswith("Unnamed:"):
            df = df.drop(columns=c)

    # ---------- 2) Find/confirm timestamp column ----------
    if ts_col is None:
        candidates = ["Timestamp", "Time", "Datetime", "DateTime", "Local Time", "timestamp"]
        ts_col = next((c for c in candidates if c in df.columns), None)
        # If none of the known names exist, but the first column parses as datetime, use it
        if ts_col is None and not df.empty:
            first_col = df.columns[0]
            parsed = pd.to_datetime(df[first_col], errors="coerce")
            if parsed.notna().mean() > 0.9:  # mostly valid datetimes
                ts_col = first_col

    # ---------- 3) Trim by 'Dexcom GL' leading/trailing NAs if possible ----------
    if "Dexcom GL" in df.columns:
        first_valid = df["Dexcom GL"].first_valid_index()
        last_valid  = df["Dexcom GL"].last_valid_index()
        if first_valid is not None and last_valid is not None and first_valid <= last_valid:
            df = df.loc[first_valid:last_valid].reset_index(drop=True)

    # ---------- 4) Clip glucose values to [40, 400] where those columns exist ----------
    for col in ["Libre GL", "Dexcom GL"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].apply(lambda x: 40 if pd.notna(x) and x < 40
                                              else (400 if pd.notna(x) and x > 400
                                                    else x))

    # ---------- 5) If an image exists but meal type is missing, remove the image path ----------
    if "Image path" in df.columns and "Meal Type" in df.columns:
        df.loc[df["Image path"].notna() & df["Meal Type"].isna(), "Image path"] = np.nan

    # ---------- 6) Delete unreferenced photos (only if folder exists) ----------
    images_to_delete = set()
    if os.path.isdir(image_dir) and "Image path" in df.columns:
        try:
            all_images = set(os.listdir(image_dir))
            valid_images = set(
                df["Image path"].dropna().apply(lambda x: os.path.basename(str(x))).tolist()
            )
            images_to_delete = all_images - valid_images
            for img in images_to_delete:
                try:
                    os.remove(os.path.join(image_dir, img))
                except FileNotFoundError:
                    pass
        except PermissionError:
            # If permission issues occur, skip deletion silently
            pass

    # ---------- 7) Save back to the SAME CSV without index ----------
    # Keep the timestamp column as a normal column, not as index
    df.to_csv(csv_path, index=False)

    print(f"✅ Cleaned dataframe saved to: {csv_path}")
    print(f"🗑️ Deleted {len(images_to_delete)} unused images.")
    print(f"📊 Final dataframe shape: {df.shape}")

    return df

# ======================== Filter and Round Timestamp Function ========================
def filter_and_round_timestamp(
    df: pd.DataFrame,
    ts_col: str = "Timestamp",
    image_col: str = "Image path",
    meal_col: str = "Meal Type",
    subject: str | None = None,
):
    """
    Keep only rows with non-empty image paths, round timestamps to the nearest 5 minutes,
    standardize 'Meal Type' values, and add a 'subject' column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    ts_col : str, default "Timestamp"
        Name of the timestamp column.
    image_col : str, default "Image path"
        Name of the image path column.
    meal_col : str, default "Meal Type"
        Name of the meal type column to be standardized.
    subject : str or None
        If provided, assigns this subject ID (e.g., "CGMacros-007") to a new column.
        If None, the function will try to infer it from existing columns or the image path.

    Returns
    -------
    pd.DataFrame
        A cleaned dataframe containing:
          - only rows with valid image paths
          - a rounded timestamp column 'ts_5m_round'
          - standardized 'Meal Type' values
          - a 'subject' column
    """
    dff = df.copy()

    # Keep only rows with valid image paths
    if image_col not in dff.columns:
        raise KeyError(f"Column '{image_col}' not found.")
    dff = dff[dff[image_col].notna() & (dff[image_col].astype(str).str.strip() != "")]

    # Convert timestamp to datetime and round to nearest 5 minutes
    if ts_col not in dff.columns:
        raise KeyError(f"Column '{ts_col}' not found.")
    dff[ts_col] = pd.to_datetime(dff[ts_col], errors="coerce")
    dff["ts_5m_round"] = dff[ts_col].dt.round("5min")

    # Standardize 'Meal Type' if available
    if meal_col in dff.columns:
        dff[meal_col] = dff[meal_col].apply(_normalize_meal_type)

    # Add a 'subject' column
    dff["subject"] = _infer_subject(dff, subject, image_col)

    # Drop irrelevant columns
    drop_cols = [
        "Libre GL", "Dexcom GL", "HR", "Steps", "METs",
        "Calories (Activity)", "Intensity"
    ]
    drop_cols = [c for c in drop_cols if c in dff.columns]
    dff = dff.drop(columns=drop_cols, errors="ignore")

    return dff


# ---------- Helper: standardize meal type ----------
def _normalize_meal_type(x):
    """
    Standardize meal type strings to one of:
      Breakfast / Lunch / Dinner / Snack.
    Handles capitalization, plural forms, trailing digits, and whitespace.
    """
    if pd.isna(x):
        return x
    t = str(x).strip().lower()

    # Remove trailing numbers (e.g., "snack 1" -> "snack")
    t = re.sub(r"\s*\d+$", "", t).strip()
    # Replace underscores or hyphens with spaces
    t = t.replace("_", " ").replace("-", " ").strip()

    # Mapping of known aliases
    aliases = {
        "breakfast": "Breakfast",
        "bf": "Breakfast",
        "brkfast": "Breakfast",

        "lunch": "Lunch",
        "lnch": "Lunch",

        "dinner": "Dinner",
        "supper": "Dinner",

        "Snacks": "Snack",
        "snack": "Snack",
        "snacks": "Snack",
        "snack 1": "Snack",
    }

    if t in aliases:
        return aliases[t]

    # Fallback: title-case the string
    return t.title()


# ---------- Helper: infer subject ----------
def _infer_subject(dff: pd.DataFrame, subject_arg: str | None, image_col: str):
    """
    Determine the subject ID.
    Priority:
      1) subject_arg (explicitly provided)
      2) existing 'subject' or 'Subject' column
      3) extract from image path if it contains 'CGMacros-xxx/'
      4) fallback to NA
    """
    if subject_arg is not None:
        return subject_arg

    # Use existing subject column if present
    for cand in ["subject", "Subject"]:
        if cand in dff.columns:
            return dff[cand]

    # Try to parse from image path
    if image_col in dff.columns:
        def parse_from_path(p):
            if pd.isna(p):
                return pd.NA
            s = str(p)
            m = re.search(r"(CGMacros-\d{3})", s)
            return m.group(1) if m else pd.NA
        parsed = dff[image_col].apply(parse_from_path)
        if parsed.notna().any():
            return parsed

    # Otherwise return NA
    return pd.NA

# ======================== Further Preprocessing Functions ========================
def find_ts_col(df, candidates=POSSIBLE_TS_COLS):
    """Return the first matching timestamp column name; raise if not found."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Cannot find a timestamp column. Tried: {candidates}")

def resample_gl_hr_to_5min(df, ts_col, keep_cols=("Dexcom GL", "HR")):
    """
    Keep only Timestamp + selected value columns, round timestamp to nearest 5 minutes,
    and aggregate duplicates by mean. After aggregation, round Dexcom GL and HR to integers.
    Missing values are preserved (no filling here).
    """
    cols = [ts_col] + [c for c in keep_cols if c in df.columns]
    dff = df.loc[:, cols].copy()

    # Convert timestamp to datetime
    dff[ts_col] = pd.to_datetime(dff[ts_col], errors="coerce")
    dff = dff.dropna(subset=[ts_col])

    # Convert value columns to numeric
    for c in keep_cols:
        if c in dff.columns:
            dff[c] = pd.to_numeric(dff[c], errors="coerce")

    # Round timestamps to nearest 5 minutes
    dff["ts_5m"] = dff[ts_col].dt.round("5min")

    # Aggregate duplicates (mean ignoring NaN)
    out = (
        dff.groupby("ts_5m")[list(set(dff.columns) & set(keep_cols))]
           .mean()
           .reset_index()
           .rename(columns={"ts_5m": "Timestamp"})
    )

    # Round Dexcom GL and HR to integers (nullable Int64)
    for c in ["Dexcom GL", "HR"]:
        if c in out.columns:
            out[c] = out[c].round(0).astype("Int64")

    # Order columns and sort chronologically
    value_cols_present = [c for c in keep_cols if c in out.columns]
    out = out[["Timestamp"] + value_cols_present].sort_values("Timestamp").reset_index(drop=True)
    return out

def build_subject_id(folder_name):
    """Return folder name as subject/segment identifier."""
    return folder_name

def _assign_chronological_splits(df, ts_col="Timestamp", ratios=(0.6, 0.2, 0.2)):
    """
    Add a 'Set' column with train/val/test by chronological 6:2:2 split.
    Handles small-N robustly and ensures all parts sum to N.
    """
    dff = df.sort_values(ts_col).reset_index(drop=True).copy()
    n = len(dff)
    if n == 0:
        dff["Set"] = pd.Series(dtype="string")
        return dff

    # base counts
    n_train = int(n * ratios[0])
    n_val   = int(n * ratios[1])
    # put remainder into test to cover total
    n_test  = n - (n_train + n_val)

    # minimal safeguards for tiny series
    if n >= 1 and n_train == 0:
        n_train = 1
        if n_val + n_test + n_train > n:
            # reduce test first, then val if needed
            if n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
    if n >= 3 and n_test == 0:
        n_test = 1
        if n_train > 1:
            n_train -= 1
        elif n_val > 0:
            n_val -= 1

    # indices
    i_tr_end = n_train
    i_va_end = n_train + n_val

    set_labels = pd.Series(["train"] * n)
    if n_val > 0:
        set_labels[i_tr_end:i_va_end] = "val"
    if n_test > 0:
        set_labels[i_va_end:] = "test"

    dff["Set"] = set_labels.astype("string")
    return dff

def process_all_datasets(base_dir="./CGMacros_clean"):
    """
    For each dataset folder under base_dir:
      - read {folder}.csv
      - keep [Timestamp, Dexcom GL, HR]
      - round timestamps to 5-min bins and aggregate duplicates
      - round GL & HR values to integers
      - perform linear interpolation for missing values (rounded) except CGMacros-018 and CGMacros-026
      - add 'subject' and 'segment' columns (identical)
      - add 'Set' (train/val/test) by chronological 6:2:2 split
      - save to {folder}_gl_hr_5min.csv
    """
    # datasets to skip interpolation
    #excluded = {"CGMacros-018", "CGMacros-026"}
    excluded = {}

    for dataset in sorted(os.listdir(base_dir)):
        dataset_path = os.path.join(base_dir, dataset)
        if not os.path.isdir(dataset_path):
            continue

        csv_file = os.path.join(dataset_path, f"{dataset}.csv")
        if not os.path.exists(csv_file):
            continue

        try:
            df = pd.read_csv(csv_file)
            ts_col = find_ts_col(df)
            resampled = resample_gl_hr_to_5min(df, ts_col, keep_cols=("Dexcom GL", "HR"))

            # Linear interpolation (and rounding) for all except excluded datasets
            if dataset not in excluded:
                for c in ["Dexcom GL", "HR"]:
                    if c in resampled.columns:
                        resampled[c] = (
                            resampled[c]
                            .astype("float")  # ensure numeric for interpolate
                            .interpolate(method="linear", limit_direction="both")
                            .round(0)
                            .astype("Int64")
                        )
                print(f"{dataset}: ✅ Linear interpolation + integer rounding applied.")
            else:
                print(f"{dataset}: ❌ Interpolation skipped (excluded).")

            # Add subject and segment columns
            sid = build_subject_id(dataset)
            resampled["subject"] = sid
            resampled["segment"] = sid

            # Chronological 6:2:2 split with column 'Set'
            resampled = _assign_chronological_splits(resampled, ts_col="Timestamp", ratios=(0.6, 0.2, 0.2))

            # Save result
            out_path = os.path.join(dataset_path, f"{dataset}_gl_hr_5min.csv")
            resampled.to_csv(out_path, index=False)
            print(f"✅ Saved {out_path} ({len(resampled)} rows)\n")

        except Exception as e:
            print(f"❌ Error processing {dataset}: {e}\n")



def main():
    # Duplicate the original CGMacros folder
    duplicate_folder(original_dir)

    base_dir = './Data/CGMacros_clean/'
    OUTPUT = os.path.join(base_dir, "CGMacros_gl_hr_5min_long.csv")

    # Remove CGMacros-007 entirely
    target = os.path.join(base_dir, 'CGMacros-007')

    if os.path.exists(target):
        shutil.rmtree(target)
        print(f"✅ Deleted folder and all contents: {target}")
    else:
        print(f"⚠️ Folder not found: {target}")

    # Clean each dataset in the cleaned CGMacros directory
    for dataset in os.listdir(base_dir):
        dataset_path = os.path.join(base_dir, dataset)
        if os.path.isdir(dataset_path):
            csv_file = os.path.join(dataset_path, f"{dataset}.csv")
            photos_dir = os.path.join(dataset_path, 'photos')
            clean_cgmacros(csv_file, photos_dir)

    # === Filter and Round Timestamps ===

    for dataset in sorted(os.listdir(base_dir)):
        dataset_path = os.path.join(base_dir, dataset)
        if not os.path.isdir(dataset_path):
            continue

        csv_file = os.path.join(dataset_path, f"{dataset}.csv")
        if not os.path.exists(csv_file):
            continue

        try:
            df = pd.read_csv(csv_file)
            filtered = filter_and_round_timestamp(df, subject=dataset)


            # Save to new CSV in the same folder
            out_file = os.path.join(dataset_path, f"{dataset}_images_only.csv")
            filtered.to_csv(out_file, index=False)

            print(f"✅ Saved {out_file} ({len(filtered)} rows)")

        except Exception as e:
            print(f"❌ Error processing {dataset}: {e}")

    cgmacros001_food_path = os.path.join(base_dir, 'CGMacros-001', 'CGMacros-001_images_only.csv')
    df_food = pd.read_csv(cgmacros001_food_path)
    df_food['Fiber'] = df_food['Fiber'].fillna(0)
    df_food = df_food.rename(columns={"Amount Consumed ": "Amount Consumed"})
    df_food.to_csv(cgmacros001_food_path, index=False)

    process_all_datasets(base_dir=base_dir)

    # Deal with CGMacros-018 and CGMacros-026 separately
    ## CGMacros-018: Remove records between Jan 29 00:00 and Feb 7 10:16,
    user_18_path = os.path.join(base_dir, 'CGMacros-018', 'CGMacros-018_gl_hr_5min.csv')
    df_18 = pd.read_csv(user_18_path)

    df_18["Timestamp"] = pd.to_datetime(df_18["Timestamp"])

    ## Remove records between Jan 29 00:00 and Feb 7 10:16
    start_time = pd.to_datetime("2024-01-29 00:00")
    end_time = pd.to_datetime("2024-02-07 10:16")
    df_18_filtered = df_18[(df_18["Timestamp"] < start_time) | (df_18["Timestamp"] > end_time)]


    ## Save records before Jan 29 00:00 into new file
    cutoff_time = pd.to_datetime("2024-01-29 00:00")

    df_18_before = df_18_filtered[df_18_filtered["Timestamp"] < cutoff_time]
    df_18_before["segment"] = "CGMacros-018_a"

    out_path_18a = os.path.join(base_dir, 'CGMacros-018', 'CGMacros-018_gl_hr_5min_a.csv')
    df_18_before.to_csv(out_path_18a, index=False)
    print(f"✅ Saved {out_path_18a} ({len(df_18_before)} rows)")

    df_18_after = df_18_filtered[df_18_filtered["Timestamp"] >= cutoff_time]
    ## Reset set separation
    start_val_idx = int(len(df_18_filtered) * 0.6 - len(df_18_before))
    start_test_idx = start_val_idx + int(len(df_18_filtered) * 0.2)
    df_18_after.reset_index(drop=True, inplace=True)
    df_18_after["Set"] = "train"
    df_18_after.loc[start_val_idx:start_test_idx - 1, "Set"] = "val"
    df_18_after.loc[start_test_idx:, "Set"] = "test"
    df_18_after["segment"] = "CGMacros-018_b"

    out_path_18b = os.path.join(base_dir, 'CGMacros-018', 'CGMacros-018_gl_hr_5min_b.csv')
    df_18_after.to_csv(out_path_18b, index=False)
    print(f"✅ Saved {out_path_18b} ({len(df_18_after)} rows)")

    ## CGMacros-026: Remove records between Mar 30 22:12 and Apr 01 14:41,
    user_26_path = os.path.join(base_dir, 'CGMacros-026', 'CGMacros-026_gl_hr_5min.csv')

    df_26 = pd.read_csv(user_26_path)
    df_26["Timestamp"] = pd.to_datetime(df_26["Timestamp"])

    ## Remove records Mar 30 22:12 - Apr 1 14:41
    start_time = pd.to_datetime("2021-03-30 22:12")
    end_time = pd.to_datetime("2021-04-01 14:41")
    df_26_filtered = df_26[(df_26["Timestamp"] < start_time) | (df_26["Timestamp"] > end_time)]


    ## Save records before Mar 30 22:12 into new file
    cutoff_time = pd.to_datetime("2021-03-30 22:12")

    df_26_before = df_26_filtered[df_26_filtered["Timestamp"] < cutoff_time]
    df_26_before["segment"] = "CGMacros-026_a"

    out_path_26a = os.path.join(base_dir, 'CGMacros-026', 'CGMacros-026_gl_hr_5min_a.csv')
    df_26_before.to_csv(out_path_26a, index=False)
    print(f"✅ Saved {out_path_26a} ({len(df_26_before)} rows)")

    df_26_after = df_26_filtered[df_26_filtered["Timestamp"] >= cutoff_time]
    ## Reset set separation
    start_val_idx = int(len(df_26_filtered) * 0.6 - len(df_26_before))
    start_test_idx = start_val_idx + int(len(df_26_filtered) * 0.2)
    df_26_after.reset_index(drop=True, inplace=True)
    df_26_after["Set"] = "train"
    df_26_after.loc[start_val_idx:start_test_idx - 1, "Set"] = "val"
    df_26_after.loc[start_test_idx:, "Set"] = "test"
    df_26_after["segment"] = "CGMacros-026_b"

    out_path_26b = os.path.join(base_dir, 'CGMacros-026', 'CGMacros-026_gl_hr_5min_b.csv')
    df_26_after.to_csv(out_path_26b, index=False)
    print(f"✅ Saved {out_path_26b} ({len(df_26_after)} rows)")

    all_rows = []

    for subj in sorted(os.listdir(base_dir)):
        subj_dir = os.path.join(base_dir, subj)
        if not os.path.isdir(subj_dir):
            continue

        main_csv = os.path.join(subj_dir, f"{subj}_gl_hr_5min.csv")

        extension_csvs = [
            os.path.join(subj_dir, f"{subj}_gl_hr_5min_a.csv"),
            os.path.join(subj_dir, f"{subj}_gl_hr_5min_b.csv")
        ]

        has_extension = any(os.path.exists(x) for x in extension_csvs)

        dfs = []

        if not has_extension and os.path.exists(main_csv):
            df0 = pd.read_csv(main_csv)
            df0["subject"] = subj
            dfs.append(df0)

        if has_extension:
            for ext in extension_csvs:
                if os.path.exists(ext):
                    df_ext = pd.read_csv(ext)
                    df_ext["subject"] = subj
                    dfs.append(df_ext)

        if dfs:
            df_subj = pd.concat(dfs, axis=0, ignore_index=True)
            all_rows.append(df_subj)

    big_df = pd.concat(all_rows, axis=0, ignore_index=True)

    big_df.to_csv(OUTPUT, index=False)
    print(f"[Done] Save long data：{OUTPUT}")
    print(f"[Rows] {big_df.shape[0]:,} 行")

    print("✅ All preprocessing complete.")

if __name__ == "__main__":
    main()
    