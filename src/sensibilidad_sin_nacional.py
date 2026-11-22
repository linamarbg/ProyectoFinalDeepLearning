"""Sensibilidad sin `frac_caida_nacional_t` (preregistro v2, sección 9: análisis exploratorio).

La auditoría de fuga dio AUC adversarial 0,99 para `frac_caida_nacional_t`. Esta corrida repite la
definitiva sin esa covariable, para ver cuánto depende de ella el resultado. No decide nada: el
análisis confirmatorio es el de `definitiva.py` con las 33 covariables.

Uso, desde un commit que contenga la etiqueta `preregistro-e2` y sin cambios en `src/`:
    python src/sensibilidad_sin_nacional.py --confirmar --salida "$DIR_DRIVE/sensibilidad_sin_nacional"

Por defecto corre los tres de mejor rango medio del análisis confirmatorio (TFT, Transformer y
PatchTST) con las semillas 1, 2 y 3. Cada modelo usa la misma configuración y la misma tasa que en la
definitiva; solo cambia que la covariable no llega al modelo, así que tiene 32 en lugar de 33.

Cada corrida evalúa 2025 una sola vez, como la definitiva. La salida debe ser una carpeta propia:
el script se niega a escribir en la de la definitiva, porque las corridas tienen los mismos nombres
(`tft_p0_s1`) y el registro de evaluaciones las daría por hechas.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

import config
import ventanas
from definitiva import ELEGIDA_MLP, TASA_MLP, TASAS_E2, armar, correr_definitiva, exigir_preregistro_e2

VARIABLE = "frac_caida_nacional_t"
MODELOS = ["tft", "transformer", "patchtst"]
SEMILLAS = [1, 2, 3]


@contextmanager
def sin_covariable(nombre: str = VARIABLE):
    """Quita `nombre` de la lista cerrada de covariables mientras dura el bloque.

    `ventanas` importa la lista por nombre, así que se cambia allí y en `config`.

    Raises
    ------
    ValueError
        Si la columna no está en la lista o lleva indicador de ausencia.
    """
    if nombre not in config.COVARIABLES:
        raise ValueError(f"{nombre} no está en config.COVARIABLES.")
    if nombre in config.CON_INDICADOR:
        raise ValueError(f"{nombre} lleva indicador de ausencia: quitarla exige quitar también el indicador.")
    originales = (config.COVARIABLES, ventanas.COVARIABLES)
    reducida = [c for c in config.COVARIABLES if c != nombre]
    config.COVARIABLES = ventanas.COVARIABLES = reducida
    try:
        yield reducida
    finally:
        config.COVARIABLES, ventanas.COVARIABLES = originales


def exigir_salida_propia(salida: Path) -> None:
    """Se niega a escribir en una carpeta de la corrida definitiva."""
    if "definitiva" in Path(salida).name.lower():
        raise ValueError(f"{salida} parece la carpeta de la definitiva: usa una carpeta propia.")


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--confirmar", action="store_true", help="obligatorio: evalúa 2025")
    args.add_argument("--salida", type=Path, required=True, help="carpeta propia, distinta de la definitiva")
    args.add_argument("--modelos", nargs="+", default=MODELOS)
    args.add_argument("--semillas", nargs="+", type=int, default=SEMILLAS)
    a = args.parse_args()
    if not a.confirmar:
        print("Esta corrida evalúa 2025 una vez por corrida: agrega --confirmar.")
        return 2
    exigir_salida_propia(a.salida)
    exigir_preregistro_e2()
    fabricas, configuraciones, fuera = armar(pd.read_csv(TASAS_E2), pd.read_csv(ELEGIDA_MLP),
                                             pd.read_csv(TASA_MLP))
    if fuera:
        print(f"Sin sus tres tasas: {', '.join(fuera)}.")
    with sin_covariable() as covariables:
        print(f"Sin {VARIABLE}: {len(config.COVARIABLES_LOG) + len(covariables)} covariables.")
        a.salida.mkdir(parents=True, exist_ok=True)
        (a.salida / "sensibilidad.json").write_text(json.dumps(
            {"sin": VARIABLE, "modelos": a.modelos, "semillas": a.semillas,
             "covariables": config.COVARIABLES_LOG + covariables}, indent=2, ensure_ascii=False))
        fallidas = correr_definitiva(a.salida, fabricas, configuraciones, semillas=a.semillas, solo=a.modelos)
    return 1 if fallidas else 0


if __name__ == "__main__":
    sys.exit(main())
