#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 18:10:34 2026

@author: cotelo
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import HOLDING_COST_RATIO, LEAD_TIME_DAYS, TARGET_SERVICE_LEVEL


def simulate_inventory_policy(
    forecasts_df: pd.DataFrame,
    policy: str = "quantile_p90",
    lead_time_days: int = LEAD_TIME_DAYS,
    service_level: float = TARGET_SERVICE_LEVEL,
) -> pd.DataFrame:
    """Simula reposición diaria por SKU y compara política probabilística vs. clásica."""
    z = float(norm.ppf(service_level))
    results = []

    for item_id, grp in forecasts_df.groupby("item_id", observed=True):
        grp = grp.sort_values("d_num")
        demand = grp["demand"].to_numpy(dtype=float)
        price = float(grp["sell_price"].dropna().iloc[-1]) if grp["sell_price"].notna().any() else 1.0
        holding_daily = price * HOLDING_COST_RATIO / 365.0

        if policy == "quantile_p90":
            rop = grp["p90"].to_numpy(dtype=float) * np.sqrt(lead_time_days)
        elif policy == "classical_normal":
            sigma = np.maximum((grp["p90"] - grp["p10"]).to_numpy(dtype=float) / (2 * 1.2816), 0.1)
            rop = grp["p50"].to_numpy(dtype=float) * lead_time_days + z * sigma * np.sqrt(lead_time_days)
        else:
            raise ValueError(f"Política no soportada: {policy}")

        order_up_to = np.maximum(rop * 1.5, grp["p50"].to_numpy(dtype=float) * (lead_time_days + 7))

        on_hand = float(rop[0])
        pipeline: list[tuple[int, float]] = []
        total_demand = 0.0
        fulfilled = 0.0
        stockout_days = 0
        inv_sum = 0.0

        for t, d_t in enumerate(demand):
            arrivals = sum(q for arr_t, q in pipeline if arr_t == t)
            on_hand += arrivals
            pipeline = [(arr_t, q) for arr_t, q in pipeline if arr_t > t]

            sold = min(on_hand, d_t)
            fulfilled += sold
            total_demand += d_t
            if d_t > on_hand:
                stockout_days += 1
            on_hand = max(0.0, on_hand - d_t)
            inv_sum += on_hand

            inv_position = on_hand + sum(q for _, q in pipeline)
            if inv_position <= rop[t]:
                order_qty = max(0.0, order_up_to[t] - inv_position)
                if order_qty > 0:
                    pipeline.append((t + lead_time_days, order_qty))

        avg_inv = inv_sum / max(len(demand), 1)
        fill_rate = fulfilled / total_demand if total_demand > 0 else 1.0
        results.append({
            "item_id": item_id,
            "abc_xyz": grp["abc_xyz"].iloc[0],
            "policy": policy,
            "fill_rate": fill_rate,
            "stockout_days": stockout_days,
            "avg_inventory_units": avg_inv,
            "holding_cost_period": avg_inv * holding_daily * len(demand),
        })

    return pd.DataFrame(results)