"""Corrida definitiva del Entregable 2: el MLP de la búsqueda y los diez del Top 10, semillas 1 a 8, en 2025.

Uso, solo desde el commit de la etiqueta `preregistro-e2` o uno posterior, sin cambios en `src/`:
    python src/definitiva.py --confirmar --salida "$DIR_SALIDA"
    python src/definitiva.py --confirmar --salida "$DIR_SALIDA" --modelos tft     # repartir entre sesiones

En Colab el código llega por un *bundle*; debe llevar la etiqueta:
    git bundle create pipeline.bundle lina/entregable2 preregistro-e2

Modelos (sección 3 de `preregistro/preregistro_e2.md`):

* `mlp_e2`: la ganadora de la búsqueda de la sección 14 (`resultados/arquitectura_mlp_elegida.csv`)
  con la tasa que fijó la búsqueda (`resultados/arquitectura_mlp_tasa.csv`).
* Los diez del Top 10 (`modelos_publicados.MODELOS_E2`): los publicados con la arquitectura de su
  artículo y los cuatro sin diseño publicado con la de referencia de la sección 14.3, cada uno con la
  tasa que fijó `tasa_publicados.py` en `resultados/publicados_tasa.csv`. Un modelo sin sus tres tasas
  probadas no entra y se informa (regla de caída del preregistro).

La lineal, el MLP, la CNN y la LSTM del Entregable 1 ya evaluaron 2025 y no se vuelven a correr: el
análisis usa sus predicciones guardadas. Este script se niega a correrlos.

Todos entrenan igual que en la búsqueda (lote 512, hasta 100 épocas, paciencia 10, pérdida MAE) y con
`correr.correr_prueba` en dos etapas: primero fija la mejor época E con parada temprana y después
reentrena desde cero con todo el entrenamiento durante E épocas. Ese segundo modelo evalúa 2025, una
sola vez por corrida y con el hash verificado. Una corrida cortada durante el entrenamiento se retoma
desde su checkpoint; una que ya evaluó la prueba se salta. Si una corrida falló durante la evaluación,
su intento ya está consumido: se informa y se sigue con las demás, y repetirla exige borrar su fila de
`resultados/evaluaciones_prueba.csv` a mano y declararlo.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from config import SALIDA

RAIZ = Path(__file__).resolve().parents[1]
ETIQUETA = "preregistro-e2"
TASAS_E2 = RAIZ / "resultados" / "publicados_tasa.csv"
ELEGIDA_MLP = RAIZ / "resultados" / "arquitectura_mlp_elegida.csv"
TASA_MLP = RAIZ / "resultados" / "arquitectura_mlp_tasa.csv"
SEMILLAS_DEFINITIVAS = [1, 2, 3, 4, 5, 6, 7, 8]
MLP_E2 = "mlp_e2"
YA_EVALUADOS_E1 = {"lineal", "mlp", "cnn", "lstm"}
# De la más rápida a la más lenta, por los tiempos por época en T4 (los nuevos, aproximados).
ORDEN = ["dlinear", MLP_E2, "rnn", "gru", "tcn", "nhits", "transformer", "itransformer", "nbeats", "patchtst", "tft"]


def _git(raiz: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(raiz), *args], capture_output=True, text=True)


def exigir_preregistro_e2(raiz: Path = RAIZ, etiqueta: str = ETIQUETA) -> None:
    """Se niega a seguir si el preregistro v2 no está etiquetado en este código.

    Exige que exista `preregistro/preregistro_e2.md`, que la etiqueta exista, que el commit actual la
    contenga y que `src/` no tenga cambios sin commit.

    Raises
    ------
    RuntimeError
        Con la condición que falla.
    """
    ruta = Path(raiz) / "preregistro" / "preregistro_e2.md"
    if not ruta.exists():
        raise RuntimeError(f"No está el preregistro del Entregable 2: {ruta}.")
    if _git(raiz, "rev-parse", "--verify", "--quiet", f"refs/tags/{etiqueta}^{{commit}}").returncode != 0:
        raise RuntimeError(f"Falta la etiqueta {etiqueta}: el preregistro v2 no está cerrado.")
    if _git(raiz, "merge-base", "--is-ancestor", etiqueta, "HEAD").returncode != 0:
        raise RuntimeError(f"El commit actual no contiene la etiqueta {etiqueta}.")
    if _git(raiz, "diff", "--quiet", "HEAD", "--", "src").returncode != 0:
        raise RuntimeError("Hay cambios sin commit en src/: la corrida no sería reproducible.")


def _elegir_tasa(t: pd.DataFrame) -> float:
    return float(t.sort_values(["mae_parada", "tasa_aprendizaje"]).iloc[0]["tasa_aprendizaje"])


def desde_mlp_e2(elegida: pd.DataFrame, tasas_mlp: pd.DataFrame) -> tuple[dict, dict]:
    """Fábrica y configuración del MLP ganador de la búsqueda."""
    from arquitecturas import construir, enumerar
    from busqueda import ENTRENAMIENTO
    from busqueda_arquitectura import TASAS

    if len(elegida) != 1:
        raise ValueError("Se esperaba una sola arquitectura elegida del MLP.")
    if tasas_mlp["tasa_aprendizaje"].nunique() < len(TASAS):
        raise ValueError("Falta el paso de tasa de la búsqueda del MLP.")
    fila = enumerar().set_index("arquitectura").loc[elegida["ganadora"].iloc[0]]
    anchos = tuple(int(fila[f"w{i}"]) for i in (1, 2, 3))
    patron = tuple(int(fila[f"b{i}"]) for i in (1, 2, 3))

    def fabrica(d):
        return construir("mlp", d, anchos, patron)

    return {MLP_E2: fabrica}, {MLP_E2: {"tasa_aprendizaje": _elegir_tasa(tasas_mlp), **ENTRENAMIENTO}}


def desde_top10(tasas: pd.DataFrame) -> tuple[dict, dict, list[str]]:
    """Fábricas y configuraciones del Top 10 con la tasa elegida de cada uno.

    Returns
    -------
    (fabricas, configuraciones, fuera): `fuera` son los modelos del Top 10 sin sus tres tasas probadas.
    """
    from busqueda import ENTRENAMIENTO
    from modelos_publicados import MODELOS_E2, construir_e2
    from tasa_publicados import ABANDONO_CABEZA, TASAS

    fabricas, configuraciones, fuera = {}, {}, []
    for nombre in MODELOS_E2:
        t = tasas[tasas["modelo"] == nombre]
        if t["tasa_aprendizaje"].nunique() < len(TASAS):
            fuera.append(nombre)
            continue
        fabricas[nombre] = lambda d, n=nombre: construir_e2(n, d, ABANDONO_CABEZA)
        configuraciones[nombre] = {"tasa_aprendizaje": _elegir_tasa(t), **ENTRENAMIENTO}
    return fabricas, configuraciones, fuera


def armar(tasas: pd.DataFrame, elegida: pd.DataFrame, tasas_mlp: pd.DataFrame) -> tuple[dict, dict, list[str]]:
    """El MLP del Entregable 2 y los del Top 10 que tienen su tasa."""
    f, c = desde_mlp_e2(elegida, tasas_mlp)
    f10, c10, fuera = desde_top10(tasas)
    return {**f, **f10}, {**c, **c10}, fuera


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


def correr_definitiva(salida: Path, fabricas: dict, configuraciones: dict,
                      semillas: list[int] = SEMILLAS_DEFINITIVAS, dispositivo=None,
                      solo: list[str] | None = None) -> list:
    """Corre las corridas pendientes y devuelve las que no pudieron evaluar.

    Raises
    ------
    ValueError
        Si se pide un modelo del Entregable 1 o uno sin configuración.
    """
    from correr import PLIEGUE_PRUEBA, PruebaYaEvaluada, correr_prueba
    from entrenamiento import ConfigEntrenamiento

    repetidos = (set(solo or []) | set(fabricas)) & YA_EVALUADOS_E1
    if repetidos:
        raise ValueError(f"Ya evaluaron 2025 en el Entregable 1 y no se repiten: {sorted(repetidos)}.")
    if solo is not None:
        desconocidos = set(solo) - set(fabricas)
        if desconocidos:
            raise ValueError(f"Modelos sin configuración: {sorted(desconocidos)}.")
        fabricas = {m: fabricas[m] for m in solo}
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
        print(f"{cfg.id}: MAE {m['mae']:.5f}", flush=True)
    return fallidas


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--confirmar", action="store_true", help="obligatorio: evalúa 2025")
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--modelos", nargs="+", help="por defecto, todos los que tienen su tasa")
    a = args.parse_args()
    if not a.confirmar:
        print("La corrida definitiva evalúa 2025 una sola vez por corrida: agrega --confirmar.")
        return 2
    exigir_preregistro_e2()
    fabricas, configuraciones, fuera = armar(pd.read_csv(TASAS_E2), pd.read_csv(ELEGIDA_MLP),
                                             pd.read_csv(TASA_MLP))
    if fuera:
        print(f"Sin sus tres tasas, fuera de la corrida (regla de caída): {', '.join(fuera)}.")
    for m, c in configuraciones.items():
        print(f"{m}: tasa {c['tasa_aprendizaje']:g}")
    fallidas = correr_definitiva(a.salida, fabricas, configuraciones, solo=a.modelos)
    return 1 if fallidas else 0


if __name__ == "__main__":
    sys.exit(main())
