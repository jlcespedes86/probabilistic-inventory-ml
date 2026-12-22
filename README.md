# Probabilistic Inventory ML — M5 Forecasting (Walmart)

Pipeline end-to-end en Python para **pronóstico probabilístico por cuantiles** ($P_{10}, P_{50}, P_{90}$) con LightGBM y **simulación prescriptiva de políticas de inventario** sobre el dataset completo **M5 Forecasting (Accuracy)** (10 tiendas, 30.490 SKUs, días `d_1` a `d_1941`).

El objetivo del proyecto no es quedarse en el error puntual ($\hat{y}$), sino auditar el trade-off operacional entre **nivel de servicio (Fill Rate)**, **días de quiebre de stock** y **costo de mantenimiento (holding cost)**, segmentando el comportamiento por **ABC/XYZ**.

---

## Arquitectura del repositorio

```text
probabilistic-inventory-ml/
├── app/
│   └── dashboard.py                  # Dashboard interactivo en Streamlit
├── data/
│   ├── raw/                          # CSVs originales de M5 (ignorado en Git)
│   └── processed/
│       ├── forecast_metrics.csv      # Pinball Loss y Coverage por tienda
│       ├── inventory_summary.csv     # Comparativa global por tienda y política
│       ├── inventory_by_abc_xyz.csv  # Desglose por segmento ABC/XYZ
│       └── stores/                   # Shards Parquet por tienda (ignorado en Git)
├── docs/
│   └── figures/                      # PNGs exportados para documentación
├── notebooks/
│   └── 01_resultados_y_abc_xyz.ipynb # Lectura ejecutiva y exportación gráfica
├── src/
│   ├── __init__.py
│   ├── config.py                     # Rutas, cuantiles, parámetros logísticos y SAFE_N_JOBS
│   ├── features.py                   # Ingesta por bloques (staging), ABC/XYZ y lags >= 28d
│   ├── forecasting.py                # LightGBM quantile + monotonicidad + métricas
│   ├── inventory.py                  # Simulación diaria: quantile_p90 vs. classical_normal
│   └── run_pipeline.py               # Orquestador CLI (--stores, --skip-shards)
├── tests/
│   ├── conftest.py                   # Ajuste de sys.path para pytest
│   └── test_inventory.py             # Pruebas unitarias de simulación y Pinball Loss
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md

## Visualizaciones

![Calibración por tienda](docs/figures/calibration_by_store.png)
![Comparativa de políticas](docs/figures/policy_comparison_stores.png)
![Fill Rate por ABC/XYZ](docs/figures/abc_xyz_fill_rate.png)

