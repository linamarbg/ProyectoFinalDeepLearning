"""Fija la tasa de aprendizaje de los diez modelos del Top 10 del Entregable 2.

Uso, en Colab con `--salida "$DIR_SALIDA"`:
    python src/tasa_publicados.py                      # los diez modelos, las tres tasas
    python src/tasa_publicados.py --modelos tft        # solo uno, para repartir entre sesiones
    python src/tasa_publicados.py --elegir             # muestra la tasa elegida de cada modelo

Mismo protocolo con que se fijó la tasa del MLP en la búsqueda de arquitectura: pliegue k4, semilla 0,
las 3 tasas del Entregable 1, tope de 100 épocas, paciencia 10 y lote de 512. Los pesos ven el
entrenamiento interno y cada tasa se califica con el MAE del bloque interno de parada temprana. El
bloque externo de k4 y la prueba de 2025 no se tocan. La arquitectura de cada modelo es la de su
artículo o, sin diseño publicado (GRU, RNN simple, TCN, Transformer), la de referencia de la sección
14.3, y no se busca; el abandono de la cabeza común queda en 0, como en las arquitecturas que
ganaron la búsqueda del MLP.

Guarda una fila por entrenamiento en `resultados/publicados_tasa.csv` y salta lo ya hecho, así que
una sesión cortada se retoma llamándolo de nuevo. Gana la tasa de menor MAE; en un empate, la menor.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import SALIDA
from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entorno, entrenar, fijar_semillas
from modelos_publicados import MODELOS_E2, construir_e2
from salidas import actualizar_csv

PLIEGUE, SEMILLA = 4, 0
TASAS = [1e-4, 3e-4, 1e-3]
LOTE, PACIENCIA, EPOCAS = 512, 10, 100
ABANDONO_CABEZA = 0.0
CLAVE = ["modelo", "tasa_aprendizaje"]


def ruta(salida: Path) -> Path:
    return Path(salida) / "resultados" / "publicados_tasa.csv"


def entrenar_una(nombre: str, tasa: float, datos, salida: Path, dispositivo, max_epocas: int = EPOCAS) -> dict:
    cfg = ConfigEntrenamiento(modelo=f"pub_tasa_{nombre}_lr{tasa:g}", semilla=SEMILLA, pliegue=PLIEGUE,
                              tasa_aprendizaje=tasa, tamano_lote=LOTE, max_epocas=max_epocas, paciencia=PACIENCIA)
    fijar_semillas(SEMILLA, cfg.determinismo_estricto)
    modelo = construir_e2(nombre, datos.dimensiones, ABANDONO_CABEZA)
    carpeta = Path(salida) / "checkpoints" / "publicados_tasa"
    r = entrenar(modelo, cfg, datos.entrenamiento, datos.parada, carpeta, dispositivo)
    for ckpt in carpeta.glob(f"{cfg.id}*"):      # los de N-BEATS pesan cientos de MB: se borran al terminar
        ckpt.unlink()
    sesion = r.sesiones[-1]
    return {"modelo": nombre, "tasa_aprendizaje": tasa, "semilla": SEMILLA, "pliegue": PLIEGUE,
            "parametros": contar_parametros(modelo), "epocas": r.epocas, "mejor_epoca": r.mejor_epoca,
            "mae_parada": r.mejor_validacion,
            "perdida_entrenamiento": r.curvas[r.mejor_epoca - 1]["perdida_entrenamiento"] if r.curvas else np.nan,
            "segundos": r.segundos, "gpu": sesion["gpu"], "commit": sesion["commit"]}


def correr(salida: Path, modelos: list[str], tasas=TASAS, datos=None, dispositivo=None,
           max_epocas: int = EPOCAS) -> pd.DataFrame:
    destino = ruta(salida)
    hechas = set()
    if destino.exists():
        previas = pd.read_csv(destino)
        hechas = set(zip(previas["modelo"], previas["tasa_aprendizaje"]))
    pendientes = [(m, t) for m in modelos for t in tasas if (m, t) not in hechas]
    if pendientes:
        if datos is None:
            from correr import preparar_pliegue
            from datos import cargar_panel
            datos = preparar_pliegue(cargar_panel(), PLIEGUE)
        dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
        for k, (m, t) in enumerate(pendientes, start=1):
            fila = entrenar_una(m, t, datos, salida, dispositivo, max_epocas)
            actualizar_csv(destino, pd.DataFrame([fila]), clave=CLAVE)
            print(f"[{k}/{len(pendientes)}] {m} lr={t:g}: MAE {fila['mae_parada']:.5f} en "
                  f"{fila['mejor_epoca']}/{fila['epocas']} épocas ({fila['segundos']:.0f} s)", flush=True)
    return pd.read_csv(destino)


def elegir(tabla: pd.DataFrame, tasas=TASAS) -> pd.DataFrame:
    """La tasa de menor MAE de parada por modelo; solo de los modelos con todas las tasas corridas."""
    completos = tabla.groupby("modelo")["tasa_aprendizaje"].nunique()
    completos = completos[completos >= len(tasas)].index
    orden = tabla[tabla["modelo"].isin(completos)].sort_values(["mae_parada", "tasa_aprendizaje"])
    return orden.groupby("modelo", sort=False).head(1).reset_index(drop=True)


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--modelos", nargs="+", default=MODELOS_E2, choices=MODELOS_E2)
    args.add_argument("--elegir", action="store_true", help="no entrena: muestra la tasa elegida")
    a = args.parse_args()
    if not a.elegir:
        print("Entorno:", entorno())
        correr(a.salida, a.modelos)
    if not ruta(a.salida).exists():
        print("Aún no hay resultados.")
        return 0
    columnas = ["modelo", "tasa_aprendizaje", "mae_parada", "mejor_epoca", "epocas", "segundos"]
    with pd.option_context("display.width", 160):
        print(elegir(pd.read_csv(ruta(a.salida)))[columnas].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
