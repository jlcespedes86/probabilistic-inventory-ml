#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 18:11:35 2026

@author: cotelo
"""
import argparse
import pandas as pd

from src.config import PROCESSED_DATA_DIR, STORE_IDS
from src.features import build_store_parquet_shards
from src.forecasting import train_store_quantile_models
from src.inventory import simulate_inventory_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline M5 Forecasting Probabilístico + Inventario")
    parser.add_argument("--stores", nargs="*", default=STORE_IDS, help="Tiendas M5 a procesar")
    parser.add_argument("--skip-shards", action="store_true", help="Reusar Parquets ya generados")
    args = parser.parse_args()

    if not args.skip_shards:
        build_store_parquet_shards(store_ids=args.stores)

    forecast_metrics = []
    policy_summaries = []
    abc_xyz_rows = []

    for store_id in args.stores:
        metrics, val_preds = train_store_quantile_models(store_id)
        forecast_metrics.append(metrics)

        for policy in ["quantile_p90", "classical_normal"]:
            sim_df = simulate_inventory_policy(val_preds, policy=policy)
            policy_summaries.append({
                "store_id": store_id,
                "policy": policy,
                "mean_fill_rate": sim_df["fill_rate"].mean(),
                "total_stockout_days": sim_df["stockout_days"].sum(),
                "total_holding_cost": sim_df["holding_cost_period"].sum(),
            })

            grouped = (
                sim_df.groupby("abc_xyz", observed=True, dropna=False)
                .agg(
                    skus=("item_id", "nunique"),
                    mean_fill_rate=("fill_rate", "mean"),
                    total_stockout_days=("stockout_days", "sum"),
                    total_holding_cost=("holding_cost_period", "sum"),
                )
                .reset_index()
            )
            grouped.insert(0, "policy", policy)
            grouped.insert(0, "store_id", store_id)
            abc_xyz_rows.append(grouped)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(forecast_metrics).to_csv(PROCESSED_DATA_DIR / "forecast_metrics.csv", index=False)
    pd.DataFrame(policy_summaries).to_csv(PROCESSED_DATA_DIR / "inventory_summary.csv", index=False)
    if abc_xyz_rows:
        pd.concat(abc_xyz_rows, ignore_index=True).to_csv(
            PROCESSED_DATA_DIR / "inventory_by_abc_xyz.csv", index=False
        )
    print("Pipeline finalizado. Resumen guardado en data/processed/")


if __name__ == "__main__":
    main()