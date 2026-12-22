#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 18:56:57 2026

@author: cotelo
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DATA_DIR, STORE_IDS  # noqa: E402

st.set_page_config(
    page_title="M5 Probabilistic Inventory",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Forecasting Probabilístico y Política de Inventario (M5)")
st.caption(
    "Auditoría de calibración cuantilica (P10, P50, P90) y trade-off operativo frente a "
    "reposición clásica normal en las 10 tiendas M5."
)

summary_path = PROCESSED_DATA_DIR / "inventory_summary.csv"
metrics_path = PROCESSED_DATA_DIR / "forecast_metrics.csv"
abc_path = PROCESSED_DATA_DIR / "inventory_by_abc_xyz.csv"

if not summary_path.exists() or not metrics_path.exists():
    st.warning("Aún no hay artefactos en data/processed/. Ejecuta primero el pipeline.")
    st.stop()

metrics_df = pd.read_csv(metrics_path)
summary_df = pd.read_csv(summary_path)
abc_df = pd.read_csv(abc_path) if abc_path.exists() else pd.DataFrame()

# Sidebar de filtros
st.sidebar.header("Filtros")
stores_all = sorted(metrics_df["store_id"].astype(str).unique().tolist())
selected_stores = st.sidebar.multiselect("Tiendas", stores_all, default=stores_all)
if not selected_stores:
    st.info("Selecciona al menos una tienda en la barra lateral.")
    st.stop()

m_filt = metrics_df[metrics_df["store_id"].isin(selected_stores)].copy()
s_filt = summary_df[summary_df["store_id"].isin(selected_stores)].copy()

# Cálculos derivados de pronóstico
m_filt["pinball_total"] = m_filt["pinball_q10"] + m_filt["pinball_q50"] + m_filt["pinball_q90"]
m_filt["coverage_gap_vs_80"] = m_filt["coverage_p10_p90"] - 0.80
m_filt["tail_ratio_q90_q10"] = m_filt["pinball_q90"] / m_filt["pinball_q10"].replace(0, np.nan)

# Comparativa global entre políticas
piv_fr = s_filt.pivot(index="store_id", columns="policy", values="mean_fill_rate")
piv_so = s_filt.pivot(index="store_id", columns="policy", values="total_stockout_days")
piv_hc = s_filt.pivot(index="store_id", columns="policy", values="total_holding_cost")

q_fr = piv_fr["quantile_p90"].mean()
c_fr = piv_fr["classical_normal"].mean()
q_so = piv_so["quantile_p90"].sum()
c_so = piv_so["classical_normal"].sum()
q_hc = piv_hc["quantile_p90"].sum()
c_hc = piv_hc["classical_normal"].sum()
cov_mean = m_filt["coverage_p10_p90"].mean()

delta_so = q_so - c_so
delta_hc = q_hc - c_hc
cost_per_avoided_day = (delta_hc / abs(delta_so)) if delta_so < 0 else np.nan

# Tarjetas KPI
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Fill Rate P90 (prom.)",
    f"{q_fr * 100:.2f}%",
    delta=f"{(q_fr - c_fr) * 100:+.2f} pp vs Normal",
    help="Proporción promedio de demanda cubierta sin quiebre. Positivo indica mejor nivel de servicio.",
)
k2.metric(
    "Días de quiebre P90",
    f"{int(q_so):,}",
    delta=f"{int(delta_so):+,} días vs Normal",
    delta_color="inverse",
    help="Suma de días con stock agotado en la selección. Un delta negativo significa menos faltantes.",
)
k3.metric(
    "Holding cost P90",
    f"{q_hc:,.1f}",
    delta=f"{delta_hc:+,.1f} vs Normal",
    delta_color="inverse",
    help="Costo acumulado de mantener inventario. Audita el impacto en capital de trabajo.",
)
k4.metric(
    "Cobertura [P10, P90]",
    f"{cov_mean * 100:.2f}%",
    delta=f"{(cov_mean - 0.80) * 100:+.2f} pp vs 80%",
    help="Porcentaje de valores reales dentro de la banda P10-P90. >80% indica intervalo conservador.",
)
k5.metric(
    "Δ Holding / día evitado",
    "N/A" if pd.isna(cost_per_avoided_day) else f"{cost_per_avoided_day:+.2f}",
    help="Cambio en holding cost por cada día de quiebre reducido frente a classical_normal.",
)

with st.expander("Guía rápida: cómo interpretar cada indicador"):
    st.markdown(
        """
        - **Pinball Loss (`q10`, `q50`, `q90`):** error asimétrico por cuantil (menor es mejor). Penaliza más vender de menos en `q90` y vender de más en `q10`.
        - **Coverage `[P10, P90]`:** calibración empírica del intervalo. Valores por encima de `0.80` protegen mejor ante colas altas, pero pueden inflar inventario si son excesivos.
        - **Fill Rate:** porcentaje de demanda satisfecha con stock disponible.
        - **Stockout Days:** frecuencia acumulada de quiebres; útil para medir exposición operativa.
        - **Holding Cost & Δ Holding / día evitado:** traduce el cambio de política a costo financiero por día de quiebre mitigado.
        """
    )

tab_resumen, tab_tiendas, tab_abc, tab_sku = st.tabs(
    ["Resumen y tablas", "Comparativa por tienda", "Segmento ABC/XYZ", "Banda por SKU"]
)

with tab_resumen:
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Métricas de pronóstico y calibración")
        st.dataframe(
            m_filt[
                [
                    "store_id",
                    "pinball_q10",
                    "pinball_q50",
                    "pinball_q90",
                    "pinball_total",
                    "tail_ratio_q90_q10",
                    "coverage_p10_p90",
                    "coverage_gap_vs_80",
                ]
            ].round(4),
            use_container_width=True,
        )
    with c_right:
        st.subheader("Políticas de inventario por tienda")
        st.dataframe(
            s_filt.sort_values(["store_id", "policy"]).round(4),
            use_container_width=True,
        )

with tab_tiendas:
    gap_df = pd.DataFrame(
        {
            "fill_rate_gap_pp": (piv_fr["quantile_p90"] - piv_fr["classical_normal"]) * 100,
            "stockout_days_saved": piv_so["classical_normal"] - piv_so["quantile_p90"],
            "holding_cost_diff": piv_hc["quantile_p90"] - piv_hc["classical_normal"],
        }
    )
    st.subheader("Ganancia de `quantile_p90` frente a `classical_normal`")
    st.dataframe(gap_df.round(2), use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        st.caption("Fill Rate por tienda")
        st.bar_chart(piv_fr)
    with g2:
        st.caption("Días de quiebre ahorrados (positivo = mejor con P90)")
        st.bar_chart(gap_df[["stockout_days_saved"]])

with tab_abc:
    if abc_df.empty:
        st.info("No se encontró `inventory_by_abc_xyz.csv`.")
    else:
        abc_filt = abc_df[abc_df["store_id"].isin(selected_stores)].copy()
        sel_store_abc = st.selectbox("Tienda para desglose ABC/XYZ", selected_stores, key="abc_store")
        sub_abc = abc_filt[abc_filt["store_id"] == sel_store_abc]
        st.dataframe(sub_abc.round(4), use_container_width=True)

        if {"abc_xyz", "policy", "mean_fill_rate"}.issubset(sub_abc.columns):
            piv_abc = sub_abc.pivot(index="abc_xyz", columns="policy", values="mean_fill_rate")
            st.caption("Fill Rate por segmento ABC/XYZ (A/B/C = volumen, X/Y/Z = variabilidad)")
            st.bar_chart(piv_abc)

with tab_sku:
    available_forecasts = [
        s for s in STORE_IDS
        if (PROCESSED_DATA_DIR / f"val_forecasts_{s}.parquet").exists()
    ]
    if not available_forecasts:
        st.info(
            "No hay archivos `val_forecasts_<store>.parquet` en `data/processed/`. "
            "Si borraste los Parquets intermedios para ahorrar disco, esta pestaña quedará inactiva."
        )
    else:
        store_fc = st.selectbox("Tienda con pronósticos", available_forecasts, key="fc_store")
        fc_df = pd.read_parquet(PROCESSED_DATA_DIR / f"val_forecasts_{store_fc}.parquet")
        items = sorted(fc_df["item_id"].astype(str).unique().tolist())
        sel_item = st.selectbox("SKU", items[:500])
        sku_df = fc_df[fc_df["item_id"].astype(str) == sel_item].sort_values("d_num")
        st.line_chart(sku_df.set_index("d_num")[["demand", "p10", "p50", "p90"]])