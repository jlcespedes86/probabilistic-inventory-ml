#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 18:23:52 2026

@author: cotelo
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
STORES_DIR = PROCESSED_DATA_DIR / "stores"
STAGING_DIR = PROCESSED_DATA_DIR / "_staging"

SALES_FILE = RAW_DATA_DIR / "sales_train_evaluation.csv"
CALENDAR_FILE = RAW_DATA_DIR / "calendar.csv"
PRICES_FILE = RAW_DATA_DIR / "sell_prices.csv"

# M5 completo: 10 tiendas, 30,490 SKUs (d_1 a d_1941)
STORE_IDS = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3",
]

HORIZON_DAYS = 28
VAL_DAYS = 28
QUANTILES = [0.10, 0.50, 0.90]

# Parámetros logísticos para política de inventario
LEAD_TIME_DAYS = 3
HOLDING_COST_RATIO = 0.20
STOCKOUT_PENALTY_MULT = 3.0
TARGET_SERVICE_LEVEL = 0.95

# Chunks más pequeños reducen el pico de RAM durante el melt
MELT_CHUNK_ROWS = 500
SAFE_N_JOBS = max(1, min(4, os.cpu_count() or 4))

LGBM_BASE_PARAMS = {
    "objective": "quantile",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample_for_bin": 50000,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "random_state": 42,
    "n_jobs": SAFE_N_JOBS,
    "max_bin": 255,
    "verbose": -1,
}