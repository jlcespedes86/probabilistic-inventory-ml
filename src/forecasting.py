#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 18:01:28 2026

@author: cotelo
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    HORIZON_DAYS,
    LGBM_BASE_PARAMS,
    PROCESSED_DATA_DIR,
    QUANTILES,
    STORES_DIR,
    VAL_DAYS,
)

FEATURE_COLS = [
    "d_num", "wm_yr_wk", "wday", "month", "year",
    "weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap", "sell_price", "price_rel_28", "price_pct_change_7",
    "abc_xyz", "dept_id", "cat_id", "item_id",
    f"lag_{HORIZON_DAYS}",
    f"lag_{HORIZON_DAYS + 7}",
    f"lag_{HORIZON_DAYS + 14}",
    f"lag_{HORIZON_DAYS + 28}",
    "roll_mean_7", "roll_std_7",
    "roll_mean_14", "roll_std_14",
    "roll_mean_28", "roll_std_28",
    "roll_mean_56", "roll_std_56",
]

CAT_FEATURE_COLS = [
    "weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "abc_xyz", "dept_id", "cat_id", "item_id",
]



def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def train_store_quantile_models(store_id: str) -> tuple[dict[str, float], pd.DataFrame]:
    path = STORES_DIR / f"{store_id}.parquet"
    df = pd.read_parquet(path)

    max_d = int(df["d_num"].max())
    val_start = max_d - VAL_DAYS + 1
    train_end = val_start - 1

    valid_mask = df[f"lag_{HORIZON_DAYS}"].notna()
    train_df = df[valid_mask & (df["d_num"] <= train_end)].copy()
    val_df = df[valid_mask & (df["d_num"] >= val_start)].copy()

    cat_cols = [c for c in CAT_FEATURE_COLS if c in FEATURE_COLS]
    for c in cat_cols:
        train_df[c] = train_df[c].astype("category")
        val_df[c] = val_df[c].astype("category")
    
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["demand"].to_numpy(dtype=np.float32)
    X_val = val_df[FEATURE_COLS]
    y_val = val_df["demand"].to_numpy(dtype=np.float32)

    preds: dict[float, np.ndarray] = {}
    metrics: dict[str, float] = {"store_id": store_id}
    models_dir = PROCESSED_DATA_DIR / "models" / store_id
    models_dir.mkdir(parents=True, exist_ok=True)

    for q in QUANTILES:
        params = {**LGBM_BASE_PARAMS, "objective": "quantile", "alpha": q}
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        q_pred = np.clip(model.predict(X_val), 0.0, None)
        preds[q] = q_pred
        metrics[f"pinball_q{int(q * 100)}"] = pinball_loss(y_val, q_pred, q)
        model.booster_.save_model(str(models_dir / f"lgb_q{int(q * 100)}.txt"))

    q_low, q_mid, q_high = QUANTILES[0], QUANTILES[1], QUANTILES[2]
    p_low = np.minimum(preds[q_low], preds[q_mid])
    p_high = np.maximum(preds[q_high], preds[q_mid])

    metrics["coverage_p10_p90"] = float(np.mean((y_val >= p_low) & (y_val <= p_high)))

    out_preds = val_df[["store_id", "item_id", "d_num", "demand", "sell_price", "abc_xyz"]].copy()
    out_preds["p10"] = p_low
    out_preds["p50"] = preds[q_mid]
    out_preds["p90"] = p_high
    out_preds.to_parquet(PROCESSED_DATA_DIR / f"val_forecasts_{store_id}.parquet", index=False)

    return metrics, out_preds