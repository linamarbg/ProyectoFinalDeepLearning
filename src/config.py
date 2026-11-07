"""Constantes del proyecto: rutas, partición, variables de entrada y ventana provisional.

Las decisiones de fondo están en DECISIONES.md. Este archivo solo las vuelve código.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
PANEL = DATOS / "panel_corredores.parquet"
DIVIPOLA = DATOS / "divipola_municipios.csv"

# En Colab, DIR_SALIDA apunta a la carpeta de Drive para que nada se pierda si se corta la sesión.
SALIDA = Path(os.environ.get("DIR_SALIDA", RAIZ))

# Partición de DECISIONES.md, por semana objetivo.
FIN_TRAIN = pd.Timestamp("2024-10-21")
INICIO_TEST = pd.Timestamp("2025-01-06")
FIN_TEST = pd.Timestamp("2025-12-29")

# Validación de origen móvil, la misma del proyecto anterior.
N_EXTERNOS = 4        # cuatro bloques de validación
SEMANAS_EXTERNO = 52  # cada bloque cubre 52 semanas completas
N_INTERNOS = 3        # bloques internos de ventana creciente
HUECO = 8             # semanas entre entrenamiento y validación: la longitud de base8

# Provisional hasta que Camilo defina la ventana en eda/decisiones_para_modelos.md.
VENTANA_PROVISIONAL = 26

UMBRAL_INTERRUPCION = 0.5    # razón de abastecimiento que define una interrupción
UMBRAL_Y = math.log(1.5)     # la misma regla en la escala de y_reg: log1p(0,5)

OBJETIVO = "y_reg"

# Lista cerrada de entradas: una columna que no esté aquí no llega a ningún modelo.
# Todas se conocen al cierre de la semana t. festivos_t1, sem_sin y sem_cos describen la semana
# objetivo, pero son calendario y se conocen de antemano.
DINAMICAS_LOG = ["n_envios8", "n_alimentos8", "antig_sem", "ratio_t", "ratio_t_1"]
DINAMICAS = [
    "log_base8", "cv8", "pend8_rel", "activas8", "activas26", "frac_caida_mercado_t",
    "frac_caida_nacional_t", "festivos_t1", "sem_sin", "sem_cos", "sh_verduras", "sh_frutas",
    "sh_tuberculos", "sh_granos", "sh_lacteos", "sh_carnes", "sh_pescados", "frac_caida_mpio_t",
    "frac_caida_vec_t", "tasa_int_vec26", "tasa_int_mpio26",
    "y_rezago",  # y_reg de la fila t-1: habla de la semana t, así que ya se conoce en t
]
ESTATICAS_LOG = ["dist_km"]
ESTATICAS = ["mismo_depto", "local", "pdet_origen"]
CATEGORICAS = ["mercado", "depto_origen", "cod_mpio", "grupo_dom"]
