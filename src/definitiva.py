"""Corrida definitiva: los tres modelos base y la referencia lineal, con las semillas 1 a 8, en 2025.

Uso, solo después de cerrar el preregistro (fecha y commit, sin PENDIENTE):
    python src/definitiva.py --confirmar --salida "$DIR_SALIDA"

Cada modelo usa la configuración de `resultados/busqueda_elegidas.csv`, la que fijó la búsqueda, y corre
con `correr.correr_prueba` en dos etapas: primero fija la mejor época E con parada temprana, y después
reentrena desde cero con todo el entrenamiento durante E épocas. Ese segundo modelo evalúa 2025, una sola
vez por corrida y con el hash verificado. La lineal es una referencia: en `estadistica/` entra con
`--referencias`, no como cuarto modelo base. Una corrida cortada durante el entrenamiento se retoma desde su
checkpoint; una que ya evaluó la prueba se salta. Si una corrida falló durante la evaluación, su intento
ya está consumido: se informa y se sigue con las demás, y repetirla exige borrar su fila de
`resultados/evaluaciones_prueba.csv` a mano y declararlo.

Las 8 semillas salen de la sección 6 del preregistro: con Holm sobre los 3 pares, el Wilcoxon exacto
bilateral necesita al menos 8 para que el p ajustado pueda bajar de 0,05.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from config import SALIDA

RAIZ = Path(__file__).resolve().parents[1]
PREREGISTRO = RAIZ / "preregistro" / "borrador_preregistro.md"
ELEGIDAS = RAIZ / "resultados" / "busqueda_elegidas.csv"
SEMILLAS_DEFINITIVAS = [1, 2, 3, 4, 5, 6, 7, 8]
ORDEN = ["lineal", "mlp", "cnn", "lstm"]   # de la más rápida a la más lenta


def exigir_preregistro_cerrado(ruta: Path = PREREGISTRO) -> None:
    """Se niega a seguir si el preregistro no tiene fecha de cierre y commit.

    Raises
    ------
    RuntimeError
        Si alguno de los dos campos sigue en PENDIENTE.
    """
    texto = ruta.read_text(encoding="utf-8")
    for campo in ("**Fecha de cierre:**", "**Commit del código:**"):
        linea = next((l for l in texto.splitlines() if l.startswith(campo)), None)
        if linea is None or "PENDIENTE" in linea:
            raise RuntimeError(f"El preregistro no está cerrado: falta {campo} en {ruta}.")


def corridas_pendientes(salida: Path, modelos: list[str], semillas: list[int]) -> tuple[list, list]:
    """Separa las corridas por hacer de las que ya consumieron su evaluación sin terminar.

    Returns
    -------
    (pendientes, fallidas): listas de (modelo, semilla). Una corrida con fila en
    `evaluaciones_prueba.csv` y sin métricas de prueba falló durante la evaluación.
    """
    from correr import PLIEGUE_PRUEBA

    def ids(ruta: Path, filtro=None) -> set:
        if not ruta.exists():
            return set()
        t = pd.read_csv(ruta)
        if filtro is not None:
            t = t[filtro(t)]
        return set(t["corrida"])

    resultados = Path(salida) / "resultados"
    evaluadas = ids(resultados / "evaluaciones_prueba.csv")
    terminadas = ids(resultados / "metricas_por_corrida.csv", lambda t: t["conjunto"] == "prueba")
    pendientes, fallidas = [], []
    for modelo in modelos:
        for semilla in semillas:
            corrida = f"{modelo}_p{PLIEGUE_PRUEBA}_s{semilla}"
            if corrida in terminadas:
                continue
            (fallidas if corrida in evaluadas else pendientes).append((modelo, semilla))
    return pendientes, fallidas


def correr_definitiva(salida: Path, elegidas: pd.DataFrame, semillas: list[int] = SEMILLAS_DEFINITIVAS,
                      dispositivo=None) -> list:
    """Corre las corridas pendientes y devuelve las que no pudieron evaluar."""
    from correr import PLIEGUE_PRUEBA, PruebaYaEvaluada, correr_prueba
    from entrenamiento import ConfigEntrenamiento
    from piloto import desde_busqueda

    fabricas, configuraciones = desde_busqueda(elegidas)
    modelos = [m for m in ORDEN if m in fabricas] + sorted(set(fabricas) - set(ORDEN))
    pendientes, fallidas = corridas_pendientes(salida, modelos, semillas)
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
        print(f"{cfg.id}: MAE {m['mae']:.5f}")
    return fallidas


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--confirmar", action="store_true", help="obligatorio: evalúa 2025")
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--elegidas", type=Path, default=ELEGIDAS)
    a = args.parse_args()
    if not a.confirmar:
        print("La corrida definitiva evalúa 2025 una sola vez por corrida: agrega --confirmar.")
        return 2
    exigir_preregistro_cerrado()
    fallidas = correr_definitiva(a.salida, pd.read_csv(a.elegidas))
    return 1 if fallidas else 0


if __name__ == "__main__":
    sys.exit(main())
