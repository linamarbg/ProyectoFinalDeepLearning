# Análisis confirmatorio del Entregable 2

Generado por `estadistica/ejecutar_e2.py`. δ = 0.0032. Pérdida: MAE semanal (52 semanas de 2025),
promediada sobre las semillas. Diferencia = modelo − referencia (negativa: el modelo es mejor).

## Métricas por modelo

| Modelo | Semillas | MAE (media ± DE) | RMSE | MASE | AUC interrupción |
| --- | --- | --- | --- | --- | --- |
| tft | 8 | 0.2729 ± 0.0011 | 0.4134 | 0.7881 | 0.7517 |
| transformer | 8 | 0.2737 ± 0.0008 | 0.4080 | 0.7903 | 0.7565 |
| cnn | 8 | 0.2739 ± 0.0004 | 0.4022 | 0.7910 | 0.7623 |
| patchtst | 8 | 0.2741 ± 0.0011 | 0.4027 | 0.7913 | 0.7551 |
| mlp | 8 | 0.2741 ± 0.0004 | 0.4026 | 0.7915 | 0.7579 |
| lstm | 8 | 0.2743 ± 0.0006 | 0.4007 | 0.7920 | 0.7566 |
| rnn | 8 | 0.2743 ± 0.0006 | 0.4029 | 0.7921 | 0.7588 |
| gru | 8 | 0.2747 ± 0.0008 | 0.4063 | 0.7931 | 0.7497 |
| mlp_e2 | 8 | 0.2748 ± 0.0005 | 0.4029 | 0.7934 | 0.7580 |
| dlinear | 8 | 0.2751 ± 0.0003 | 0.4025 | 0.7942 | 0.7626 |
| nbeats | 8 | 0.2753 ± 0.0003 | 0.4058 | 0.7948 | 0.7528 |
| tcn | 8 | 0.2756 ± 0.0007 | 0.4048 | 0.7958 | 0.7559 |
| nhits | 8 | 0.2757 ± 0.0015 | 0.4063 | 0.7961 | 0.7525 |
| itransformer | 8 | 0.2758 ± 0.0006 | 0.4060 | 0.7962 | 0.7509 |
| lineal | 8 | 0.2829 ± 0.0009 | 0.4027 | 0.8167 | 0.7637 |
| mediana_entrenamiento | 1 | 0.3060 | 0.4087 | 0.8834 | 0.5000 |
| persistencia | 1 | 0.3450 | 0.5078 | 0.9962 | 0.5838 |
| ingenuo_estacional | 1 | 0.3764 | 0.5429 | 1.0868 | 0.5850 |

## F1: frente a la CNN del Entregable 1

| Modelo | Diferencia | IC 95 % (bloques) | p DM | p Holm | p Wilcoxon semanas | dz | Decisión (preregistro) | Lectura A.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| patchtst | +0.00011 | -0.00014 a +0.00037 | 0.45 | 0.45 | 0.74 | 0.11 | equivalente | equivalente |
| tft | -0.00099 | -0.00151 a -0.00050 | 0.00012 | 0.00055 | 0.00034 | -0.58 | no concluyente | significativa sin relevancia (mejor) |
| itransformer | +0.00180 | +0.00131 a +0.00230 | 2.2e-08 | 1.3e-07 | 6.6e-07 | 0.92 | no concluyente | significativa sin relevancia (peor) |
| dlinear | +0.00113 | +0.00081 a +0.00143 | 7.4e-10 | 5.2e-09 | 6.3e-08 | 1.05 | no concluyente | significativa sin relevancia (peor) |
| nbeats | +0.00134 | +0.00093 a +0.00176 | 3.7e-11 | 2.9e-10 | 1.7e-08 | 1.16 | no concluyente | significativa sin relevancia (peor) |
| nhits | +0.00177 | +0.00138 a +0.00217 | 1.5e-13 | 1.5e-12 | 1.7e-09 | 1.38 | no concluyente | significativa sin relevancia (peor) |
| transformer | -0.00025 | -0.00056 a +0.00007 | 0.16 | 0.32 | 0.17 | -0.20 | equivalente | equivalente |
| tcn | +0.00167 | +0.00129 a +0.00205 | 5.6e-12 | 5e-11 | 3.1e-09 | 1.24 | no concluyente | significativa sin relevancia (peor) |
| gru | +0.00074 | +0.00045 a +0.00102 | 0.00011 | 0.00055 | 0.0001 | 0.58 | no concluyente | significativa sin relevancia (peor) |
| rnn | +0.00038 | +0.00011 a +0.00063 | 0.0061 | 0.018 | 0.0078 | 0.40 | no concluyente | significativa sin relevancia (peor) |

## F2: frente a la mediana del entrenamiento

| Modelo | Diferencia | IC 95 % (bloques) | p DM | p Holm | p Wilcoxon semanas | dz | Decisión (preregistro) | Lectura A.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| patchtst | -0.03188 | -0.03367 a -0.02995 | 2.3e-38 | 2.1e-37 | 3.5e-10 | -5.10 | supera | significativa y relevante (mejor) |
| tft | -0.03298 | -0.03511 a -0.03072 | 6.9e-36 | 8.6e-36 | 3.5e-10 | -4.54 | supera | significativa y relevante (mejor) |
| itransformer | -0.03019 | -0.03193 a -0.02840 | 1.6e-39 | 1.6e-38 | 3.5e-10 | -5.38 | supera | significativa y relevante (mejor) |
| dlinear | -0.03086 | -0.03282 a -0.02881 | 5.8e-37 | 3.3e-36 | 3.5e-10 | -4.77 | supera | significativa y relevante (mejor) |
| nbeats | -0.03065 | -0.03265 a -0.02850 | 8.4e-37 | 3.4e-36 | 3.5e-10 | -4.74 | supera | significativa y relevante (mejor) |
| nhits | -0.03022 | -0.03213 a -0.02816 | 8.6e-38 | 6.8e-37 | 3.5e-10 | -4.96 | supera | significativa y relevante (mejor) |
| transformer | -0.03224 | -0.03421 a -0.03008 | 5.5e-37 | 3.3e-36 | 3.5e-10 | -4.78 | supera | significativa y relevante (mejor) |
| tcn | -0.03032 | -0.03221 a -0.02830 | 3.4e-36 | 8.6e-36 | 3.5e-10 | -4.60 | supera | significativa y relevante (mejor) |
| gru | -0.03125 | -0.03315 a -0.02924 | 2.9e-36 | 8.6e-36 | 3.5e-10 | -4.62 | supera | significativa y relevante (mejor) |
| rnn | -0.03161 | -0.03356 a -0.02953 | 3.2e-37 | 2.3e-36 | 3.5e-10 | -4.83 | supera | significativa y relevante (mejor) |

## Global

- Friedman: χ² = 61.46, p = 2.9e-08; Iman–Davenport F = 10.11, p = 8.7e-13; W de Kendall = 0.59; diferencia crítica de Nemenyi = 7.01 rangos.
- Rangos medios: tft 2.50, transformer 4.12, cnn 4.25, patchtst 5.00, mlp 5.25, lstm 5.75, rnn 6.25, gru 7.88, mlp_e2 8.38, dlinear 9.75, nhits 10.50, nbeats 11.00, tcn 11.75, itransformer 12.62.
- Model Confidence Set (α = 0,10): tft.

## Adecuación (residuos semanales)

| Modelo | MZ a | MZ b | p MZ | p Ljung–Box (4) | p ARCH-LM | p BDS (descriptivo) |
| --- | --- | --- | --- | --- | --- | --- |
| mlp | 0.249 | 0.653 | 1.1e-25 | 0.86 | 0.98 | 0.61 |
| cnn | 0.241 | 0.671 | 8.2e-29 | 0.83 | 0.98 | 0.71 |
| lstm | 0.247 | 0.652 | 1.3e-24 | 0.86 | 0.99 | 0.90 |
| mlp_e2 | 0.245 | 0.663 | 2.6e-28 | 0.83 | 0.96 | 0.48 |
| patchtst | 0.285 | 0.591 | 8e-27 | 0.90 | 1.00 | 0.42 |
| tft | 0.259 | 0.641 | 8.3e-27 | 0.90 | 0.98 | 0.17 |
| itransformer | 0.282 | 0.578 | 5.1e-17 | 0.81 | 0.99 | 0.52 |
| dlinear | 0.269 | 0.620 | 6.1e-26 | 0.79 | 0.97 | 0.82 |
| nbeats | 0.246 | 0.661 | 4.5e-28 | 0.84 | 0.96 | 0.54 |
| nhits | 0.277 | 0.601 | 8.3e-25 | 0.85 | 0.97 | 0.44 |
| transformer | 0.222 | 0.710 | 2.4e-29 | 0.83 | 0.98 | 0.52 |
| tcn | 0.328 | 0.521 | 4.2e-25 | 0.75 | 0.97 | 0.70 |
| gru | 0.266 | 0.625 | 1.9e-27 | 0.88 | 0.99 | 0.27 |
| rnn | 0.275 | 0.609 | 8e-26 | 0.83 | 0.98 | 0.68 |
