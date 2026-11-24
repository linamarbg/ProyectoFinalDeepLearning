"""Semillas 9 y 10 de toda la familia de contrastes para el Entregable 3.

El enunciado del E3 exige al menos diez semillas para todos los modelos de la familia (Top 10 y
baselines fuertes). Las semillas 1 a 8 ya evaluaron 2025 en las corridas definitivas del E1 y del E2;
este script solo agrega la 9 y la 10, con exactamente las mismas configuraciones y el mismo
procedimiento de dos etapas (`correr.correr_prueba`): parada temprana para fijar la mejor época E y
reentreno con todo el entrenamiento durante E épocas, que es el modelo que evalúa 2025, una sola vez
por corrida y con el hash verificado.

Configuraciones:
* E1 (`lineal`, `mlp`, `cnn`, `lstm`): la fila elegida de `resultados/busqueda_elegidas.csv`, como en
  la definitiva del E1 (`piloto.desde_busqueda`).
* E2 (`mlp_e2` y el Top 10): `definitiva.armar` con las tasas y la arquitectura del preregistro v2.

No toca las semillas 1 a 8: se niega a correrlas. Escribe en su propia carpeta de salida para no mezclar
`evaluaciones_prueba.csv` con las definitivas anteriores. Si la sesión se corta, volver a correr retoma
lo que falta y salta lo evaluado.

Uso (en Colab, con GPU):
    python src/semillas_e3.py --confirmar --salida "$DIR_DRIVE/semillas_e3_a" --modelos tft tcn
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from config import RAIZ

SEMILLAS_E3 = [9, 10]
E1 = ["lineal", "mlp", "cnn", "lstm"]
SALIDA = "salida_semillas_e3"


def fabricas_y_configuraciones() -> tuple[dict, dict]:
    """Las mismas fábricas y configuraciones de las definitivas del E1 y del E2."""
    from definitiva import ELEGIDA_MLP, TASA_MLP, TASAS_E2, armar
    from piloto import desde_busqueda

    f1, c1 = desde_busqueda(pd.read_csv(RAIZ / "resultados" / "busqueda_elegidas.csv"))
    f2, c2, fuera = armar(pd.read_csv(TASAS_E2), pd.read_csv(ELEGIDA_MLP), pd.read_csv(TASA_MLP))
    if fuera:
        raise ValueError(f"Modelos del E2 sin sus tasas: {fuera}.")
    f1 = {m: f1[m] for m in E1}
    c1 = {m: c1[m] for m in E1}
    return {**f1, **f2}, {**c1, **c2}


def orden(modelos: list[str]) -> list[str]:
    """De la más rápida a la más lenta: primero las del E1, luego el orden de la definitiva del E2."""
    from definitiva import ORDEN
    todos = E1 + ORDEN
    return [m for m in todos if m in modelos] + sorted(set(modelos) - set(todos))


def correr(salida: Path, fabricas: dict, configuraciones: dict, modelos: list[str],
           semillas: list[int] = SEMILLAS_E3, dispositivo=None) -> list:
    """Corre las pendientes y devuelve las que ya habían consumido su evaluación sin terminar."""
    from correr import PLIEGUE_PRUEBA, PruebaYaEvaluada, correr_prueba
    from definitiva import corridas_pendientes
    from entrenamiento import ConfigEntrenamiento

    if set(semillas) & set(range(1, 9)):
        raise ValueError("Las semillas 1 a 8 ya evaluaron 2025 en las definitivas; aquí solo van la 9 y la 10.")
    desconocidos = set(modelos) - set(fabricas)
    if desconocidos:
        raise ValueError(f"Modelos sin configuración: {sorted(desconocidos)}.")
    pendientes, fallidas = corridas_pendientes(salida, orden(modelos), semillas)
    for modelo, semilla in fallidas:
        print(f"{modelo} semilla {semilla}: ya consumió su evaluación sin terminar; no se repite.")
    for modelo, semilla in pendientes:
        cfg = ConfigEntrenamiento(modelo=modelo, semilla=semilla, pliegue=PLIEGUE_PRUEBA,
                                  **configuraciones[modelo])
        try:
            m = correr_prueba(fabricas[modelo], cfg, salida=salida, dispositivo=dispositivo, confirmar=True)
        except PruebaYaEvaluada as e:
            print(e)
            fallidas.append((modelo, semilla))
            continue
        print(f"{cfg.id}: MAE {m['mae']:.5f}", flush=True)
    return fallidas


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--confirmar", action="store_true", help="obligatorio: evalúa 2025")
    a.add_argument("--salida", type=Path, default=Path(SALIDA))
    a.add_argument("--modelos", nargs="+", help="por defecto, toda la familia")
    args = a.parse_args()
    if not args.confirmar:
        print("Cada corrida evalúa 2025 una sola vez: agrega --confirmar.")
        return 2
    from definitiva import exigir_preregistro_e2
    exigir_preregistro_e2()   # mismo código etiquetado y sin cambios en src/
    fabricas, configuraciones = fabricas_y_configuraciones()
    modelos = args.modelos or list(fabricas)
    for m in orden(modelos):
        print(f"{m}: tasa {configuraciones[m]['tasa_aprendizaje']:g}")
    fallidas = correr(args.salida, fabricas, configuraciones, modelos)
    return 1 if fallidas else 0


if __name__ == "__main__":
    sys.exit(main())
