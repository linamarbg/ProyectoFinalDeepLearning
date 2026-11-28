"""Corridas de toda la familia en los conjuntos adicionales (preregistro/conjuntos_adicionales.md, sección 6).

Dos órdenes, por conjunto:

* `tasas`: cada modelo con las tasas {1e-4, 3e-4, 1e-3}, semilla 0, sobre el bloque k4 del entrenamiento
  (`panel_adicional.preparar_validacion`). Gana la de menor MAE del bloque interno de parada; en un empate,
  la menor. Mismo protocolo de `tasa_publicados.py`. No lee la prueba.
* `definitiva`: semillas 1 a 10 con la tasa elegida y el resto de la configuración de las definitivas
  (`semillas_e3.fabricas_y_configuraciones`). Dos etapas, como `correr.correr_prueba`: parada temprana
  para fijar la época E y reentrenamiento con todo el entrenamiento durante E épocas, que evalúa la
  prueba una sola vez, con su hash verificado y constancia previa en `evaluaciones_prueba.csv`.

Cada conjunto escribe en su propia carpeta, `{salida}/{conjunto}/`. Si la sesión se corta, volver a
correr retoma lo que falta.

Uso (en Colab, con GPU):
    python src/corridas_adicionales.py tasas --conjunto ilinet --salida "$DIR" --modelos tft tcn
    python src/corridas_adicionales.py definitiva --conjunto ilinet --salida "$DIR" --confirmar
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from config import SALIDA, VENTANA
from conjuntos_adicionales import CONJUNTOS

TASAS = [1e-4, 3e-4, 1e-3]
SEMILLA_TASA = 0
PLIEGUE_TASA = 4
SEMILLAS = list(range(1, 11))


def carpeta(salida: Path, conjunto: str) -> Path:
    return Path(salida) / conjunto


def ruta_tasas(salida: Path, conjunto: str) -> Path:
    return carpeta(salida, conjunto) / "resultados" / "tasas.csv"


def familia():
    from semillas_e3 import fabricas_y_configuraciones, orden
    f, c = fabricas_y_configuraciones()
    return f, c, orden


def correr_tasas(conjunto: str, salida: Path, modelos: list[str], fabricas: dict, configuraciones: dict,
                 dispositivo=None, datos=None, tasas=TASAS) -> pd.DataFrame:
    from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entrenar, fijar_semillas
    from panel_adicional import cargar_panel_adicional, preparar_validacion
    from salidas import actualizar_csv

    destino = ruta_tasas(salida, conjunto)
    hechas = set()
    if destino.exists():
        previas = pd.read_csv(destino)
        hechas = set(zip(previas["modelo"], previas["tasa_aprendizaje"]))
    pendientes = [(m, t) for m in modelos for t in tasas if (m, t) not in hechas]
    if not pendientes:
        return pd.read_csv(destino)
    datos = datos or preparar_validacion(conjunto, cargar_panel_adicional(conjunto), VENTANA)
    dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
    dir_ckpt = carpeta(salida, conjunto) / "checkpoints" / "tasas"
    for k, (m, t) in enumerate(pendientes, start=1):
        base = {kk: v for kk, v in configuraciones[m].items() if kk != "tasa_aprendizaje"}
        cfg = ConfigEntrenamiento(modelo=f"tasa_{m}_lr{t:g}", semilla=SEMILLA_TASA, pliegue=PLIEGUE_TASA,
                                  tasa_aprendizaje=t, **base)
        fijar_semillas(SEMILLA_TASA, cfg.determinismo_estricto)
        modelo = fabricas[m](datos.dimensiones)
        r = entrenar(modelo, cfg, datos.entrenamiento, datos.parada, dir_ckpt, dispositivo)
        for ckpt in dir_ckpt.glob(f"{cfg.id}*"):
            ckpt.unlink()
        sesion = r.sesiones[-1]
        fila = {"conjunto": conjunto, "modelo": m, "tasa_aprendizaje": t, "semilla": SEMILLA_TASA,
                "parametros": contar_parametros(modelo), "epocas": r.epocas, "mejor_epoca": r.mejor_epoca,
                "mae_parada": r.mejor_validacion, "segundos": r.segundos, "gpu": sesion["gpu"],
                "commit": sesion["commit"], "fecha": str(date.today())}
        actualizar_csv(destino, pd.DataFrame([fila]), clave=["modelo", "tasa_aprendizaje"])
        print(f"[{conjunto} {k}/{len(pendientes)}] {m} lr={t:g}: MAE de parada {r.mejor_validacion:.5f} "
              f"en {r.mejor_epoca}/{r.epocas} épocas ({r.segundos:.0f} s)", flush=True)
    return pd.read_csv(destino)


def elegir(tabla: pd.DataFrame, tasas=TASAS) -> dict[str, float]:
    """La tasa de menor MAE de parada por modelo; solo modelos con las tres tasas corridas."""
    completos = tabla.groupby("modelo")["tasa_aprendizaje"].nunique()
    completos = completos[completos >= len(tasas)].index
    orden = tabla[tabla["modelo"].isin(completos)].sort_values(["mae_parada", "tasa_aprendizaje"])
    return dict(orden.groupby("modelo", sort=False).head(1)[["modelo", "tasa_aprendizaje"]].values)


def correr_definitiva(conjunto: str, salida: Path, modelos: list[str], fabricas: dict, configuraciones: dict,
                      semillas=SEMILLAS, dispositivo=None) -> list:
    """Corre las pendientes; devuelve las que consumieron su evaluación sin terminar."""
    from correr import PLIEGUE_PRUEBA, _entrenar_y_evaluar
    from definitiva import corridas_pendientes
    from entrenamiento import ConfigEntrenamiento, elegir_dispositivo, entorno, entrenar, fijar_semillas
    from panel_adicional import (cargar_panel_adicional, preparar_prueba, preparar_reentrenamiento,
                                 verificar_hash)
    from salidas import actualizar_csv

    tasas = elegir(pd.read_csv(ruta_tasas(salida, conjunto))) if ruta_tasas(salida, conjunto).exists() else {}
    sin_tasa = [m for m in modelos if m not in tasas]
    if sin_tasa:
        raise ValueError(f"{conjunto}: faltan las tres tasas de {sin_tasa}; corre primero `tasas`.")
    base = carpeta(salida, conjunto)
    pendientes, fallidas = corridas_pendientes(base, modelos, semillas)
    for modelo, semilla in fallidas:
        print(f"{conjunto} {modelo} semilla {semilla}: ya consumió su evaluación sin terminar; no se repite.")
    if not pendientes:
        return fallidas
    huella = verificar_hash(conjunto)
    p = cargar_panel_adicional(conjunto, incluir_prueba=True)
    dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
    registro = base / "resultados" / "evaluaciones_prueba.csv"
    for modelo, semilla in pendientes:
        cfg = ConfigEntrenamiento(modelo=modelo, semilla=semilla, pliegue=PLIEGUE_PRUEBA,
                                  **{**configuraciones[modelo], "tasa_aprendizaje": tasas[modelo]})
        datos = preparar_prueba(conjunto, p, VENTANA)
        fijar_semillas(semilla, cfg.determinismo_estricto)
        r1 = entrenar(fabricas[modelo](datos.dimensiones), cfg, datos.entrenamiento, datos.parada,
                      base / "checkpoints", dispositivo)
        etapa_1 = {"config": asdict(cfg), "mejor_epoca": r1.mejor_epoca, "epocas": r1.epocas,
                   "mejor_perdida_parada": r1.mejor_validacion, "segundos_entrenamiento": r1.segundos,
                   "filas": {"entrenamiento": len(datos.entrenamiento), "parada": len(datos.parada)},
                   "curvas": r1.curvas}
        del datos
        datos = preparar_reentrenamiento(conjunto, p, VENTANA)

        def dejar_constancia(cfg=cfg) -> None:
            actualizar_csv(registro, pd.DataFrame([{
                "corrida": cfg.id, "conjunto": conjunto, "fecha": str(date.today()), "hash_prueba": huella,
                "commit": entorno()["commit"]}]), clave=["corrida"])

        m = _entrenar_y_evaluar(fabricas[modelo], replace(cfg, max_epocas=r1.mejor_epoca), datos, "prueba", base,
                                dispositivo, dejar_constancia,
                                dir_checkpoints=base / "checkpoints" / "reentrenamiento", etapa_1=etapa_1)
        print(f"{conjunto} {cfg.id}: MAE {m['mae']:.5f}", flush=True)
    return fallidas


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("orden", choices=["tasas", "definitiva", "elegidas"])
    a.add_argument("--conjunto", required=True, choices=CONJUNTOS)
    a.add_argument("--salida", type=Path, default=Path(SALIDA))
    a.add_argument("--modelos", nargs="+", help="por defecto, toda la familia")
    a.add_argument("--confirmar", action="store_true", help="obligatorio en `definitiva`: evalúa la prueba")
    args = a.parse_args()
    if args.orden == "elegidas":
        print(elegir(pd.read_csv(ruta_tasas(args.salida, args.conjunto))))
        return 0
    if args.orden == "definitiva" and not args.confirmar:
        print("Cada corrida evalúa la prueba una sola vez: agrega --confirmar.")
        return 2
    from definitiva import exigir_preregistro_e2
    exigir_preregistro_e2()   # código etiquetado y sin cambios sin commit en src/
    fabricas, configuraciones, orden = familia()
    modelos = orden(args.modelos or list(fabricas))
    desconocidos = set(modelos) - set(fabricas)
    if desconocidos:
        raise ValueError(f"Modelos sin configuración: {sorted(desconocidos)}.")
    if args.orden == "tasas":
        correr_tasas(args.conjunto, args.salida, modelos, fabricas, configuraciones)
        return 0
    return 1 if correr_definitiva(args.conjunto, args.salida, modelos, fabricas, configuraciones) else 0


if __name__ == "__main__":
    sys.exit(main())
