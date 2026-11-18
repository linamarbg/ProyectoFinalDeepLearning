"""Búsqueda de arquitectura en dos fases (sección 14 del enunciado del Entregable 2).

Uso, en este orden y en Colab con `--salida "$DIR_SALIDA"`:
    python src/busqueda_arquitectura.py tasa   --familia mlp   # fija la tasa con la arquitectura de referencia
    python src/busqueda_arquitectura.py fase1  --familia mlp   # las 1.000, una semilla, épocas reducidas
    python src/busqueda_arquitectura.py fase2  --familia mlp   # 20 finalistas + la referencia, 5 semillas
    python src/busqueda_arquitectura.py elegir --familia mlp   # regla de selección declarada a priori

Todo ocurre en el pliegue k4, como la búsqueda del Entregable 1: los pesos ven el entrenamiento
interno y cada arquitectura se califica con el MAE del bloque interno de parada temprana. El bloque
externo de k4 y la prueba de 2025 no se tocan.

* **tasa:** la arquitectura de referencia (64, 64, 64) con dropout (0, 1, 0) se entrena con las 3 tasas
  del Entregable 1 y presupuesto completo; la de menor MAE queda fija para las 1.000 (sección 14.3).
* **fase1:** las 1.000 arquitecturas con la semilla 0, tope de 25 épocas (25 % de 100) y paciencia 10.
  `--parte 2/3` corre solo un tercio, para repartir el trabajo entre varias sesiones de Colab.
* **fase2:** las 20 mejores de la fase 1 más la referencia, con las semillas 1 a 5 y presupuesto
  completo (100 épocas, paciencia 10).
* **elegir:** gana la de menor MAE medio de la fase 2; si otras están a menos de δ de ella, gana la de
  menos parámetros (regla de parsimonia de la sección 14.5). Informa también el conjunto de
  indistinguibles y la correlación de rangos entre las fases.

Cada paso guarda una fila por entrenamiento en `resultados/arquitectura_<familia>_<paso>*.csv` de la
salida y salta lo que ya terminó, así que una sesión cortada se retoma llamándolo de nuevo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from arquitecturas import REFERENCIA, construir, enumerar, identificador
from config import SALIDA
from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entorno, entrenar, fijar_semillas
from salidas import actualizar_csv

PLIEGUE = 4
TASAS = [1e-4, 3e-4, 1e-3]
SEMILLA_FASE1 = 0
SEMILLAS_FASE2 = [1, 2, 3, 4, 5]
FINALISTAS = 20
DELTA = 0.0032            # margen de relevancia heredado del Entregable 1
LOTE, PACIENCIA, EPOCAS_COMPLETAS, EPOCAS_FASE1 = 512, 10, 100, 25


def _ruta(salida: Path, familia: str, paso: str, parte: str = "") -> Path:
    sufijo = f"_parte{parte.replace('/', 'de')}" if parte else ""
    return Path(salida) / "resultados" / f"arquitectura_{familia}_{paso}{sufijo}.csv"


def _leer(salida: Path, familia: str, paso: str) -> pd.DataFrame:
    """Une el archivo del paso y los de sus partes, si los hay."""
    carpeta = Path(salida) / "resultados"
    rutas = sorted([*carpeta.glob(f"arquitectura_{familia}_{paso}.csv"),
                    *carpeta.glob(f"arquitectura_{familia}_{paso}_parte*.csv")])
    if not rutas:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(r) for r in rutas], ignore_index=True)


def repartir(arquitecturas: pd.DataFrame, parte: str) -> pd.DataFrame:
    """Toma la parte i de n (`"2/3"`) en bloques alternados, para que cada una tenga anchos variados."""
    i, n = (int(x) for x in parte.split("/"))
    if not 1 <= i <= n:
        raise ValueError(f"Parte inválida: {parte}.")
    return arquitecturas.iloc[i - 1::n]


def _entrenar_una(familia, fila, semilla, tasa, max_epocas, datos, salida, dispositivo, paso) -> dict:
    anchos, patron = (fila.w1, fila.w2, fila.w3), (fila.b1, fila.b2, fila.b3)
    cfg = ConfigEntrenamiento(modelo=f"arq_{paso}_{familia}_{fila.arquitectura}_lr{tasa:g}", semilla=semilla, pliegue=PLIEGUE,
                              tasa_aprendizaje=tasa, tamano_lote=LOTE, max_epocas=max_epocas, paciencia=PACIENCIA)
    fijar_semillas(semilla, cfg.determinismo_estricto)
    modelo = construir(familia, datos.dimensiones, anchos, patron)
    carpeta = Path(salida) / "checkpoints" / f"arquitectura_{paso}"
    r = entrenar(modelo, cfg, datos.entrenamiento, datos.parada, carpeta, dispositivo)
    for ckpt in carpeta.glob(f"{cfg.id}*"):      # mil checkpoints no caben en Drive: se borran al terminar
        ckpt.unlink()
    sesion = r.sesiones[-1]
    entrenamiento_final = r.curvas[r.mejor_epoca - 1]["perdida_entrenamiento"] if r.curvas else np.nan
    return {"familia": familia, "arquitectura": fila.arquitectura, "w1": fila.w1, "w2": fila.w2, "w3": fila.w3,
            "b1": fila.b1, "b2": fila.b2, "b3": fila.b3, "semilla": semilla, "tasa_aprendizaje": tasa,
            "parametros": contar_parametros(modelo), "epocas": r.epocas, "mejor_epoca": r.mejor_epoca,
            "mae_parada": r.mejor_validacion, "perdida_entrenamiento": entrenamiento_final,
            "segundos": r.segundos, "gpu": sesion["gpu"], "commit": sesion["commit"]}


def _correr(familia, filas, semillas, tasa, max_epocas, salida, paso, parte="", dispositivo=None) -> pd.DataFrame:
    destino = _ruta(salida, familia, paso, parte)
    hechas = set()
    if destino.exists():
        previas = pd.read_csv(destino)
        hechas = set(zip(previas["arquitectura"], previas["semilla"], previas["tasa_aprendizaje"]))
    pendientes = [(f, s) for f in filas.itertuples() for s in semillas if (f.arquitectura, s, tasa) not in hechas]
    if pendientes:
        from correr import preparar_pliegue
        from datos import cargar_panel
        datos = preparar_pliegue(cargar_panel(), PLIEGUE)
        dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
        for k, (f, s) in enumerate(pendientes, start=1):
            fila = _entrenar_una(familia, f, s, tasa, max_epocas, datos, salida, dispositivo, paso)
            actualizar_csv(destino, pd.DataFrame([fila]), clave=["arquitectura", "semilla", "tasa_aprendizaje"])
            print(f"[{k}/{len(pendientes)}] {familia} {f.arquitectura} s{s}: MAE {fila['mae_parada']:.5f} "
                  f"en {fila['mejor_epoca']}/{fila['epocas']} épocas ({fila['segundos']:.0f} s)", flush=True)
    return pd.read_csv(destino)


def referencia() -> pd.DataFrame:
    w, b = REFERENCIA
    t = enumerar()
    return t[t["arquitectura"] == identificador(w, b)]


def tasa_fijada(salida: Path, familia: str) -> float:
    t = _leer(salida, familia, "tasa")
    if len(t) < len(TASAS):
        raise RuntimeError(f"Falta correr el paso `tasa` de {familia}.")
    return float(t.sort_values(["mae_parada", "tasa_aprendizaje"]).iloc[0]["tasa_aprendizaje"])


def paso_tasa(salida, familia, dispositivo=None) -> pd.DataFrame:
    for tasa in TASAS:
        _correr(familia, referencia(), [SEMILLA_FASE1], tasa, EPOCAS_COMPLETAS, salida, "tasa", dispositivo=dispositivo)
    return _leer(salida, familia, "tasa")


def finalistas(fase1: pd.DataFrame, k: int = FINALISTAS) -> pd.DataFrame:
    """Las k de menor MAE en la fase 1 (empates por menos parámetros), más la referencia si no está."""
    orden = fase1.sort_values(["mae_parada", "parametros", "arquitectura"])
    elegidas = list(orden["arquitectura"].head(k))
    ref = identificador(*REFERENCIA)
    if ref not in elegidas:
        elegidas.append(ref)
    t = enumerar()
    return t[t["arquitectura"].isin(elegidas)]


def elegir(fase1: pd.DataFrame, fase2: pd.DataFrame, delta: float = DELTA) -> dict:
    """Aplica la regla de la sección 14.5 y resume lo que pide la tabla 14.7."""
    resumen = (fase2.groupby("arquitectura")
               .agg(mae_media=("mae_parada", "mean"), mae_de=("mae_parada", "std"), semillas=("semilla", "nunique"),
                    parametros=("parametros", "first"), w1=("w1", "first"), w2=("w2", "first"), w3=("w3", "first"),
                    b1=("b1", "first"), b2=("b2", "first"), b3=("b3", "first"))
               .reset_index().sort_values(["mae_media", "parametros"]))
    mejor = resumen.iloc[0]
    empatadas = resumen[resumen["mae_media"] - mejor["mae_media"] < delta]
    ganadora = empatadas.sort_values(["parametros", "mae_media"]).iloc[0]
    rango1 = fase1.set_index("arquitectura")["mae_parada"].reindex(resumen["arquitectura"]).rank()
    rho = stats.spearmanr(rango1.to_numpy(), resumen["mae_media"].rank().to_numpy()).statistic
    borde = any(int(ganadora[w]) in (16, 256) for w in ("w1", "w2", "w3"))
    return {"ganadora": ganadora["arquitectura"], "parametros": int(ganadora["parametros"]),
            "mae_media": float(ganadora["mae_media"]), "mejor_por_mae": mejor["arquitectura"],
            "mae_mejor": float(mejor["mae_media"]), "indistinguibles": list(empatadas["arquitectura"]),
            "n_indistinguibles": len(empatadas), "spearman_fase1_fase2": float(rho),
            "ancho_en_el_borde": borde, "delta": delta, "resumen": resumen}


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("paso", choices=["tasa", "fase1", "fase2", "elegir"])
    args.add_argument("--familia", default="mlp")
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--parte", default="", help="por ejemplo 1/2, para repartir la fase 1 o la 2")
    a = args.parse_args()
    if a.paso != "elegir":
        print("Entorno:", entorno())
    if a.paso == "tasa":
        print(paso_tasa(a.salida, a.familia).to_string(index=False))
    elif a.paso == "fase1":
        todas = enumerar()
        _correr(a.familia, repartir(todas, a.parte) if a.parte else todas, [SEMILLA_FASE1],
                tasa_fijada(a.salida, a.familia), EPOCAS_FASE1, a.salida, "fase1", a.parte)
    elif a.paso == "fase2":
        fase1 = _leer(a.salida, a.familia, "fase1")
        if len(fase1) < 1000:
            raise RuntimeError(f"La fase 1 de {a.familia} tiene {len(fase1)} de 1.000 arquitecturas.")
        filas = finalistas(fase1)
        _correr(a.familia, repartir(filas, a.parte) if a.parte else filas, SEMILLAS_FASE2,
                tasa_fijada(a.salida, a.familia), EPOCAS_COMPLETAS, a.salida, "fase2", a.parte)
    else:
        r = elegir(_leer(a.salida, a.familia, "fase1"), _leer(a.salida, a.familia, "fase2"))
        r.pop("resumen").to_csv(_ruta(a.salida, a.familia, "fase2_resumen"), index=False)
        pd.DataFrame([{k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()}]).to_csv(
            _ruta(a.salida, a.familia, "elegida"), index=False)
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
