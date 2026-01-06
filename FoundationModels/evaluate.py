import numpy as np
import pandas as pd

def summarize_itemwise_errors_forecast_last_horizon(
    df_true: pd.DataFrame,
    df_pred: pd.DataFrame,
    horizon: int,
    value_col_true: str = "glucose",
    value_col_pred: str = "mean",
    item_col: str = "item_id",
    time_col: str = "timestamp",
):
    """
    Align forecast predictions with the last `horizon` ground-truth points per item_id
    WITHOUT using timestamp matching (robust to AutoGluon forecast index generation).
    """

    df_true = pd.DataFrame(df_true).copy()
    df_pred = pd.DataFrame(df_pred).copy()

    # true: per item take last horizon points (sorted by time)
    df_true = df_true.sort_values([item_col, time_col])
    true_tail = (
        df_true
        .sort_values([item_col, time_col])
        .groupby(item_col, as_index=False, group_keys=False)
        .tail(horizon)
        .copy()
    )

    # pred: assume it contains horizon points per item (or more); take last horizon rows per item by time
    df_pred = df_pred.sort_values([item_col, time_col])
    pred_tail = (
        df_pred
        .sort_values([item_col, time_col])
        .groupby(item_col, as_index=False, group_keys=False)
        .tail(horizon)
        .copy()
    )


    # align by item_id + step within horizon (0..horizon-1)
    true_tail["_step"] = true_tail.groupby(item_col).cumcount()
    pred_tail["_step"] = pred_tail.groupby(item_col).cumcount()

    aligned = true_tail[[item_col, "_step", value_col_true]].merge(
        pred_tail[[item_col, "_step", value_col_pred]],
        on=[item_col, "_step"],
        how="inner",
    )

    if aligned.empty:
        raise ValueError(
            "Alignment is empty even after last-horizon alignment. "
            "Check that df_pred contains forecast points for each item and that `horizon` is correct."
        )

    err = aligned[value_col_pred].to_numpy() - aligned[value_col_true].to_numpy()
    aligned["_abs_err"] = np.abs(err)
    aligned["_sq_err"] = err**2

    item_metrics = (
        aligned.groupby(item_col, as_index=False)
        .agg(mae=("_abs_err", "mean"), mse=("_sq_err", "mean"), n=("_abs_err", "size"))
    )
    item_metrics["rmse"] = np.sqrt(item_metrics["mse"])
    item_metrics = item_metrics[[item_col, "rmse", "mae", "n"]]

    summary = pd.DataFrame(
        {
            "metric": ["RMSE", "MAE"],
            "mean": [item_metrics["rmse"].mean(), item_metrics["mae"].mean()],
            "median": [item_metrics["rmse"].median(), item_metrics["mae"].median()],
        }
    )

    return item_metrics, summary