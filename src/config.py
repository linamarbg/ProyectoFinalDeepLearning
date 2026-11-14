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

# Propuesta de Camilo en eda/decisiones_para_modelos.md: cubre el ciclo anual.
VENTANA = 52

UMBRAL_INTERRUPCION = 0.5    # razón de abastecimiento que define una interrupción
UMBRAL_Y = math.log(1.5)     # la misma regla en la escala de y_reg: log1p(0,5)

OBJETIVO = "y_reg"

# Canales de cada semana de la ventana. Los calcula ventanas.py.
CANALES = ["nivel", "observado", "iniciado"]

# Lista cerrada de covariables de la fila t: una columna que no esté aquí no llega a ningún modelo.
# Todas se conocen al cierre de t. festivos_t1, sem_sin y sem_cos describen la semana objetivo, pero
# son calendario y se conocen de antemano. antig_sem queda fuera porque crece con el calendario.
COVARIABLES_LOG = ["n_envios8", "n_alimentos8", "ratio_t", "ratio_t_1", "dist_km"]
COVARIABLES = [
    "log_base8", "cv8", "pend8_rel", "activas8", "activas26", "frac_caida_mercado_t",
    "frac_caida_nacional_t", "festivos_t1", "sem_sin", "sem_cos", "sh_verduras", "sh_frutas",
    "sh_tuberculos", "sh_granos", "sh_lacteos", "sh_carnes", "sh_pescados", "frac_caida_mpio_t",
    "frac_caida_vec_t", "tasa_int_vec26", "tasa_int_mpio26", "mismo_depto", "local", "pdet_origen",
]
# Columnas cuyos faltantes son informativos: llevan un indicador de ausencia.
CON_INDICADOR = ["frac_caida_mpio_t", "frac_caida_vec_t", "tasa_int_vec26", "ratio_t_1"]
CATEGORICAS = ["mercado", "depto_origen", "cod_mpio", "grupo_dom"]
