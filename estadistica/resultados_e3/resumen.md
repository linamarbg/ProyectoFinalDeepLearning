# Análisis confirmatorio del Entregable 3: original frente a la familia

Generado por `estadistica/ejecutar_e3.py`. δ = 0.0032. Diferencia = original − rival (negativa: el original es mejor).

| Rival | Semillas | Dif. (semillas) | IC 95 % bloques | p t | p DM | p bootstrap | máx. p Holm | Cliff | dz | MDE 0,90 | Supera |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| patchtst | 10 | -0.00098 | -0.00135 a -0.00062 | 0.022 | 1.5e-06 | 0.0002 | 0.066 | -0.56 | -0.87 | 0.00190 | no |
| tft | 10 | +0.00020 | -0.00025 a +0.00069 | 0.67 | 0.35 | 0.41 | 0.67 | +0.30 | +0.14 | 0.00238 | no |
| itransformer | 10 | -0.00252 | -0.00302 a -0.00200 | 9.3e-06 | 2.9e-11 | 0.0002 | 0.003 | -1.00 | -2.82 | 0.00151 | no |
| dlinear | 10 | -0.00187 | -0.00224 a -0.00150 | 3.5e-07 | 1.3e-15 | 0.0002 | 0.003 | -1.00 | -4.16 | 0.00076 | no |
| nbeats | 10 | -0.00209 | -0.00252 a -0.00166 | 5.8e-06 | 1.3e-15 | 0.0002 | 0.003 | -1.00 | -2.98 | 0.00118 | no |
| nhits | 10 | -0.00237 | -0.00279 a -0.00196 | 0.00021 | 4.8e-16 | 0.0002 | 0.003 | -1.00 | -1.88 | 0.00213 | no |
| transformer | 10 | -0.00044 | -0.00081 a -0.00008 | 0.17 | 0.022 | 0.019 | 0.34 | -0.42 | -0.47 | 0.00157 | no |
| tcn | 10 | -0.00231 | -0.00279 a -0.00184 | 9.3e-06 | 3.1e-16 | 0.0002 | 0.003 | -1.00 | -2.82 | 0.00138 | no |
| gru | 10 | -0.00145 | -0.00175 a -0.00113 | 0.00065 | 8.9e-13 | 0.0002 | 0.0045 | -0.94 | -1.61 | 0.00151 | no |
| rnn | 10 | -0.00127 | -0.00161 a -0.00094 | 0.00069 | 7.7e-11 | 0.0002 | 0.0045 | -0.90 | -1.60 | 0.00134 | no |
| mlp | 10 | -0.00088 | -0.00119 a -0.00056 | 0.004 | 6.7e-06 | 0.0002 | 0.016 | -0.82 | -1.21 | 0.00122 | no |
| cnn | 10 | -0.00075 | -0.00095 a -0.00057 | 0.0013 | 2.3e-10 | 0.0002 | 0.0064 | -0.78 | -1.46 | 0.00087 | no |
| lstm | 10 | -0.00128 | -0.00165 a -0.00092 | 0.00054 | 1.4e-08 | 0.0002 | 0.0043 | -0.86 | -1.65 | 0.00130 | no |
| mlp_e2 | 10 | -0.00160 | -0.00192 a -0.00129 | 2.8e-05 | 6.9e-14 | 0.0002 | 0.003 | -0.98 | -2.46 | 0.00110 | no |
| lineal | 10 | -0.00975 | -0.01065 a -0.00887 | 2.3e-12 | 1e-28 | 0.0002 | 0.003 | -1.00 | -16.02 | 0.00103 | sí |

## Veredicto

- condicion_1_media_menor: False
- condiciones_2_y_3_contrastes: False
- contrastes_superados: 1
- contrastes: 15
- condicion_6_robusta: True
- r3_principal: False
- potencia_conjunta_delta: 0.9913593435996549
- nota: R3 completa exige además las condiciones 4 (conjuntos adicionales) y 5 (adecuación).

## Global

- Model Confidence Set (α = 0,10): original, tft.
- Friedman con Iman–Davenport (semillas como bloques): F = 18.07, p = 2.3e-25.
- Nemenyi: diferencia crítica de rangos 7.29; rango medio del original 2.70.

## Potencia y no concluyentes

| Rival | Potencia para δ (α/m) | p TOST ±δ | ROPE: P(orig. mejor) | P(equiv.) | P(rival mejor) |
| --- | --- | --- | --- | --- | --- |
| patchtst | 1.00 | 7.7e-05 | 0.00 | 1.00 | 0.00 |
| tft | 0.99 | 4.3e-05 | 0.00 | 1.00 | 0.00 |
| itransformer | 1.00 | 0.02 | 0.02 | 0.98 | 0.00 |
| dlinear | 1.00 | 3e-06 | 0.00 | 1.00 | 0.00 |
| nbeats | 1.00 | 0.00036 | 0.00 | 1.00 | 0.00 |
| nhits | 1.00 | 0.034 | 0.03 | 0.97 | 0.00 |
| transformer | 1.00 | 3e-06 | 0.00 | 1.00 | 0.00 |
| tcn | 1.00 | 0.0038 | 0.00 | 1.00 | 0.00 |
| gru | 1.00 | 8.1e-05 | 0.00 | 1.00 | 0.00 |
| rnn | 1.00 | 1.5e-05 | 0.00 | 1.00 | 0.00 |
| mlp | 1.00 | 1.6e-06 | 0.00 | 1.00 | 0.00 |
| cnn | 1.00 | 5.9e-08 | 0.00 | 1.00 | 0.00 |
| lstm | 1.00 | 1.3e-05 | 0.00 | 1.00 | 0.00 |
| mlp_e2 | 1.00 | 1.3e-05 | 0.00 | 1.00 | 0.00 |
| lineal | 1.00 | 1 | 1.00 | 0.00 | 0.00 |

Potencia conjunta para δ: 0.99.
