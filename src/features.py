#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 18:24:58 2026

@author: cotelo
"""

import shutil
import numpy as np
import pandas as pd

from src.config import (
    CALENDAR_FILE,
    HORIZON_DAYS,
    MELT_CHUNK_ROWS,
    PRICES_FILE,
    SALES_FILE,
    STAGING_DIR,
    STORE_IDS,
    STORES_DIR,
    VAL_DAYS,
)

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _optimize_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["d_num"] = df["d"].str.replace("d_", "", regex=False).astype("int16")
    for col in ["weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        df[col] = df[col].fillna("None").astype("category")
    for col in ["snap_CA", "snap_TX", "snap_WI"]:
        df[col] = df[col].astype("int8")
    keep_cols = [
        "d", "d_num", "wm_yr_wk", "wday", "month", "year",
        "weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI",
    ]
    return df[keep_cols]


def _optimize_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["store_id"] = df["store_id"].astype("category")
    df["item_id"] = df["item_id"].astype("category")
    df["wm_yr_wk"] = df["wm_yr_wk"].astype("int16")
    df["sell_price"] = df["sell_price"].astype("float32")
    return df


def _stage_melted_chunks(target_stores: list[str], calendar: pd.DataFrame, prices: pd.DataFrame) -> None:
    """Vuelca cada bloque derretido a disco por tienda para evitar acumulación en RAM."""
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    for store_id in target_stores:
        (STAGING_DIR / store_id).mkdir(parents=True, exist_ok=True)

    reader = pd.read_csv(SALES_FILE, chunksize=MELT_CHUNK_ROWS)
    part_counter = {store_id: 0 for store_id in target_stores}

    for chunk in reader:
        chunk = chunk[chunk["store_id"].isin(target_stores)]
        if chunk.empty:
            continue

        d_cols = [c for c in chunk.columns if c.startswith("d_")]
        chunk[ID_COLS] = chunk[ID_COLS].astype("category")
        chunk[d_cols] = chunk[d_cols].astype("int16")

        melted = chunk.melt(
            id_vars=ID_COLS,
            value_vars=d_cols,
            var_name="d",
            value_name="demand",
        )
        del chunk

        melted = melted.merge(calendar, on="d", how="left")
        melted.drop(columns=["d"], inplace=True)

        state_vals = melted["state_id"].astype(str)
        melted["snap"] = np.where(
            state_vals == "CA", melted["snap_CA"],
            np.where(state_vals == "TX", melted["snap_TX"], melted["snap_WI"]),
        ).astype("int8")
        melted.drop(columns=["snap_CA", "snap_TX", "snap_WI"], inplace=True)

        melted = melted.merge(
            prices,
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left",
        )

        for store_id, grp in melted.groupby("store_id", observed=True):
            store_key = str(store_id)
            if store_key not in part_counter:
                continue
            part_path = STAGING_DIR / store_key / f"part_{part_counter[store_key]:05d}.parquet"
            grp.to_parquet(part_path, index=False, compression="snappy")
            part_counter[store_key] += 1

        del melted


def add_abc_xyz_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica SKUs en ABC (volumen) y XYZ (CV de demanda) usando solo pre-validación."""
    max_d = int(df["d_num"].max())
    cutoff = max_d - (HORIZON_DAYS + VAL_DAYS)
    hist = df.loc[df["d_num"] <= cutoff, ["item_id", "demand"]]

    agg = (
        hist.groupby("item_id", observed=True)["demand"]
        .agg(total_demand="sum", mean_d="mean", std_d="std")
        .reset_index()
    )
    agg["cv"] = np.where(agg["mean_d"] > 0, agg["std_d"] / agg["mean_d"], np.inf)
    agg = agg.sort_values("total_demand", ascending=False).reset_index(drop=True)
    total_sum = max(float(agg["total_demand"].sum()), 1.0)
    cum_share = agg["total_demand"].cumsum() / total_sum

    agg["abc"] = np.where(cum_share <= 0.80, "A", np.where(cum_share <= 0.95, "B", "C"))
    agg["xyz"] = np.where(agg["cv"] <= 0.50, "X", np.where(agg["cv"] <= 1.00, "Y", "Z"))
    agg["abc_xyz"] = (agg["abc"] + agg["xyz"]).astype("category")

    abc_map = agg.set_index("item_id")["abc_xyz"]
    df["abc_xyz"] = df["item_id"].map(abc_map).astype("category")
    return df


def add_leak_free_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea lags >= HORIZON_DAYS, rolling stats y features de precio sin fuga temporal."""
    df.sort_values(["item_id", "d_num"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    item_keys = df["item_id"]
    demand_grp = df.groupby(item_keys, observed=True)["demand"]

    for lag in [HORIZON_DAYS, HORIZON_DAYS + 7, HORIZON_DAYS + 14, HORIZON_DAYS + 28]:
        df[f"lag_{lag}"] = demand_grp.shift(lag).astype("float32")

    shifted = demand_grp.shift(HORIZON_DAYS)
    shifted_grp = shifted.groupby(item_keys, observed=True)
    for win in [7, 14, 28, 56]:
        df[f"roll_mean_{win}"] = shifted_grp.transform(
            lambda s: s.rolling(win, min_periods=1).mean()
        ).astype("float32")
        df[f"roll_std_{win}"] = shifted_grp.transform(
            lambda s: s.rolling(win, min_periods=1).std()
        ).astype("float32")

    price_grp = df.groupby(item_keys, observed=True)["sell_price"]
    price_roll_mean = price_grp.transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["price_rel_28"] = (df["sell_price"] / price_roll_mean.replace(0, np.nan)).astype("float32")
    df["price_pct_change_7"] = price_grp.pct_change(7, fill_method=None).astype("float32")

    return df


def finalize_store_shards(target_stores: list[str], keep_staging: bool = False) -> None:
    """Consolida los parquets temporales tienda por tienda y escribe el resultado final."""
    STORES_DIR.mkdir(parents=True, exist_ok=True)

    for store_id in target_stores:
        stage_dir = STAGING_DIR / store_id
        parts = sorted(stage_dir.glob("part_*.parquet"))
        if not parts:
            continue

        store_df = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
        store_df = add_abc_xyz_classification(store_df)
        store_df = add_leak_free_features(store_df)

        out_path = STORES_DIR / f"{store_id}.parquet"
        store_df.to_parquet(out_path, index=False, compression="snappy")

        del store_df
        if not keep_staging and stage_dir.exists():
            shutil.rmtree(stage_dir)

    if not keep_staging and STAGING_DIR.exists() and not any(STAGING_DIR.iterdir()):
        STAGING_DIR.rmdir()


def build_store_parquet_shards(store_ids: list[str] | None = None, keep_staging: bool = False) -> None:
    """Pipeline de ingesta y features por lotes sin acumular todas las tiendas en RAM."""
    target_stores = store_ids or STORE_IDS
    calendar = _optimize_calendar(pd.read_csv(CALENDAR_FILE))
    prices = _optimize_prices(pd.read_csv(PRICES_FILE))

    _stage_melted_chunks(target_stores=target_stores, calendar=calendar, prices=prices)
    del calendar, prices
    finalize_store_shards(target_stores=target_stores, keep_staging=keep_staging)