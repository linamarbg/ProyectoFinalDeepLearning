"""Piloto de la limitación del paper guía: predicciones de validación de k4 para TFT, PatchTST y N-BEATS.

Uso, en Colab con `--salida "$DIR_SALIDA"`:
    python src/piloto_interrupciones.py

Sección 8 del preregistro del Entregable 2: la limitación a cuantificar es el error en las semanas de
interrupción frente al resto, y el piloto mira si es del TFT o compartida. Cada modelo se entrena una
vez en k4 con la semilla 0 y la tasa que fijó `tasa_publicados.py`, con `correr.correr_pliegue`:
entrena con el entrenamiento interno, para con el bloque interno de parada y predice el bloque externo
de validación de k4. La prueba de 2025 no se toca.

Las predicciones quedan en `resultados/predicciones/piloto_e2_<modelo>_s0.parquet` de la salida, y las
métricas en `resultados/metricas_por_corrida.csv`. Un modelo con sus predicciones ya guardadas se
salta, así que una sesión cortada se retoma llamándolo de nuevo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from config import SALIDA

RAIZ = Path(__file__).resolve().parents[1]
TASAS_E2 = RAIZ / "resultados" / "publicados_tasa.csv"
MODELOS_PILOTO = ["nbeats", "patchtst", "tft"]
PLIEGUE, SEMILLA = 4, 0
PREFIJO = "piloto_e2_"


def configuraciones(tasas: pd.DataFrame, modelos=MODELOS_PILOTO) -> dict[str, dict]:
    """Tasa elegida y entrenamiento de la búsqueda para cada modelo del piloto."""
    from definitiva import desde_top10

    _, c, fuera = desde_top10(tasas[tasas["modelo"].isin(modelos)])
    faltan = [m for m in modelos if m not in c]
    if faltan:
        raise ValueError(f"Sin las tres tasas probadas: {faltan}.")
    return {m: c[m] for m in modelos}


def correr(salida: Path, tasas: pd.DataFrame, modelos=MODELOS_PILOTO, panel=None, dispositivo=None) -> list[Path]:
    from correr import correr_pliegue
    from datos import cargar_panel
    from entrenamiento import ConfigEntrenamiento
    from modelos_publicados import construir_e2
    from salidas import ruta_predicciones
    from tasa_publicados import ABANDONO_CABEZA

    rutas = []
    for modelo, c in configuraciones(tasas, modelos).items():
        nombre = PREFIJO + modelo
        ruta = ruta_predicciones(nombre, SEMILLA, salida)
        rutas.append(ruta)
        if ruta.exists():
            print(f"{nombre}: ya tiene predicciones; se salta.")
            continue
        panel = panel if panel is not None else cargar_panel()
        cfg = ConfigEntrenamiento(modelo=nombre, semilla=SEMILLA, pliegue=PLIEGUE, **c)
        m = correr_pliegue(lambda d, n=modelo: construir_e2(n, d, ABANDONO_CABEZA), cfg, panel,
                           salida=salida, dispositivo=dispositivo)
        print(f"{nombre} (tasa {c['tasa_aprendizaje']:g}): MAE de validación k4 {m['mae']:.5f}", flush=True)
    return rutas


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--modelos", nargs="+", default=MODELOS_PILOTO)
    a = args.parse_args()
    for r in correr(a.salida, pd.read_csv(TASAS_E2), a.modelos):
        print("Predicciones:", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
