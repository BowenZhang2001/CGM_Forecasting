import pandas as pd
import numpy as np

def generate_sliding_windows(
    df: pd.DataFrame,
    context: int,
    horizon: int,
    stride: int,
    id_column: str = "UID",
    timestamp_column: str = "time",
    eval_mode: bool = False,
    max_context: int | None = None,
):
    """
    Train mode (eval_mode=False):
      - Sliding windows forward from start
      - window_len = context + horizon
      - UID becomes f"{uid}_{k}"

    Eval mode (eval_mode=True):
      - Sliding windows BACKWARD from the end
      - window_len = max_context + horizon (fixed across contexts)
      - Step backward by `stride` until not enough points remain
      - Adds:
          is_pred: last `horizon` points in the window
          is_ctx : within the history part (max_context), only last `context` points are True
    """

    if eval_mode:
        if max_context is None:
            raise ValueError("When eval_mode=True, you must provide max_context.")
        if context > max_context:
            raise ValueError(f"context ({context}) cannot be > max_context ({max_context}).")

    all_windows = []

    for uid, group in df.groupby(id_column):
        group = group.sort_values(timestamp_column).reset_index(drop=True)
        total_len = len(group)

        if not eval_mode:
            window_len = context + horizon
            if total_len < window_len:
                continue

            k = 0
            for start in range(0, total_len - window_len + 1, stride):
                end = start + window_len
                window = group.iloc[start:end].copy()

                k += 1
                window[id_column] = f"{uid}_{k}"

                window["is_pred"] = False
                window.loc[window.index[-horizon:], "is_pred"] = True
                all_windows.append(window)

        else:
            window_len = max_context + horizon
            if total_len < window_len:
                continue

            # backward sliding: align windows by their END index
            # end is exclusive; last possible end is total_len
            k = 0
            for end in range(total_len, window_len - 1, -stride):
                start = end - window_len
                window = group.iloc[start:end].copy()

                k += 1
                window[id_column] = f"{uid}_eval_{k}"

                # prediction horizon
                window["is_pred"] = False
                window.loc[window.index[-horizon:], "is_pred"] = True

                # visible context mask inside history part
                # history part is first max_context points of the window
                # visible context is last `context` points within that history
                window["is_ctx"] = False
                hist_end = len(window) - horizon          # exclusive end of history
                ctx_start = hist_end - context            # inclusive start of visible context
                window.loc[window.index[ctx_start:hist_end], "is_ctx"] = True

                all_windows.append(window)

    if all_windows:
        return pd.concat(all_windows, ignore_index=True)
    else:
        extra_cols = ["is_pred"] + (["is_ctx"] if eval_mode else [])
        return pd.DataFrame(columns=list(df.columns) + extra_cols)