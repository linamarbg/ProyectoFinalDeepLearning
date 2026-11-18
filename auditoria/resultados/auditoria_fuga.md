# Auditoría de fuga

| Verificación | Resultado | Cifras |
| --- | --- | --- |
| fuga_temporal | aprueba | `{"max_train": "2024-10-21", "min_test": "2025-01-06", "hueco_semanas": 11, "embargo_exigido": 8, "semana_t1_igual_t_mas_7d": true, "max_info_train": "2024-10-21"}` |
| interseccion_corredores | aprueba | `{"aplica": false, "corredores_train": 4305, "corredores_test": 3009, "interseccion": 2815, "solo_en_test": 194, "test_con_historia": 2221, "frac_test_con_historia": 0.7381}` |
| duplicados_exactos | aprueba | `{"colisiones": 0, "duplicados_clave_dentro": 0}` |
| casi_duplicados | aprueba | `{"fraccion_casi_duplicados": 0.0, "muestra_test": 5000, "umbral_distancia": 0.001, "tolerancia": 0.01}` |
| fuga_por_transformaciones | aprueba | `{}` |
| covariables_permitidas | aprueba | `{"columnas_prohibidas_en_entrada": []}` |
| fuga_por_atributos | aprueba | `{"umbral_r2": 0.3, "sospechosos": [], "top5": [["activas26", 0.0402], ["cv8", 0.0318], ["n_envios8", 0.0314], ["ratio_t", 0.0312], ["activas8", 0.0306]]}` |
| validacion_adversarial | NO aprueba | `{"auc": 0.9908, "p_permutacion": 0.0099, "B": 100, "sin_calendario": true, "umbral_auc": 0.6, "auc_univariado_top5": [["frac_caida_nacional_t", 0.7535], ["frac_caida_mercado_t", 0.5644], ["tasa_int_vec26", 0.5431], ["tasa_int_mpio26", 0.528], ["frac_caida_vec_t", 0.5268]], "covariables_con_auc_ge_0_7": ["frac_caida_nacional_t"], "auc_sin_esas_covariables": 0.7101}` |
| etiquetas_permutadas | aprueba | `{"mae_permutado": 0.3117, "mae_mediana": 0.3098}` |
