"""Corridas del modelo original del Entregable 3 (secciones 3, 5 y 6 de `experiments/protocolo.md`).

Tres pasos, en este orden:

1. **desarrollo:** variantes del diseño en los bloques k1 a k3, con las semillas 1 a 5. Es lo único
   que decide el diseño, y cada variante va a `experiments/design_log.md` (tope Nd ≤ 10). Nunca toca
   k4 ni 2025.
2. **tasa:** las tres tasas del presupuesto común {1e-4, 3e-4, 1e-3}, semilla 0, parada en k4, como
   todos los rivales. Gana la de menor MAE de parada.
3. **definitiva:** semillas 1 a 12 con `correr.correr_prueba` (dos etapas, 2025 una sola vez por
   corrida y con el hash verificado). Se niega a correr sin la etiqueta `protocolo-e3`.

Uso (en Colab, con GPU):
    python src/original_e3.py desarrollo --salida "$DIR_DRIVE/original_dev" --variantes original fija sin_regimen
    python src/original_e3.py tasa --salida "$DIR_DRIVE/original_tasa"
    python src/original_e3.py definitiva --confirmar --salida "$DIR_DRIVE/original_def" --tasa 3e-4
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd

from modelo_original import NOMBRE, construir_original

PLIEGUES_DESARROLLO = [1, 2, 3]
SEMILLAS_DESARROLLO = [1, 2, 3, 4, 5]
SEMILLAS_DEFINITIVAS = list(range(1, 13))
PLIEGUE_TASA, SEMILLA_TASA = 4, 0
TASAS = [1e-4, 3e-4, 1e-3]
TASA_DESARROLLO = 1e-4      # la de la CNN del E1 (resultados/busqueda_elegidas.csv)
ETIQUETA = "protocolo-e3"
# El modelo principal y las dos ablaciones de la sección 7. Una variante nueva del diseño se agrega
# aquí y en la bitácora antes de correrla.
VARIANTES = {
    NOMBRE: {},
    "fija": {"compuerta_fija": 0.5},
    "sin_regimen": {"peso_regimen": 0.0},
}


def nombre_corrida(variante: str) -> str:
    return NOMBRE if variante == NOMBRE else f"{NOMBRE}_{variante}"


def fabrica(variante: str):
    if variante not in VARIANTES:
        raise ValueError(f"Variante desconocida: {variante}. Las hay: {sorted(VARIANTES)}.")
    return partial(construir_original, **VARIANTES[variante])


def desarrollo(salida: Path, variantes: list[str], semillas: list[int] = SEMILLAS_DESARROLLO,
               pliegues: list[int] = PLIEGUES_DESARROLLO, dispositivo=None) -> pd.DataFrame:
    """Corre las variantes en k1 a k3 y devuelve el MAE medio por variante y pliegue."""
    from busqueda import ENTRENAMIENTO
    from correr import correr_pliegue
    from datos import cargar_panel
    from entrenamiento import ConfigEntrenamiento

    if set(pliegues) - set(PLIEGUES_DESARROLLO):
        raise ValueError("El desarrollo solo usa k1 a k3: k4 y 2025 son de confirmación.")
    p = cargar_panel()
    filas = []
    for v in variantes:
        f = fabrica(v)
        for k in pliegues:
            for s in semillas:
                cfg = ConfigEntrenamiento(modelo=nombre_corrida(v), semilla=s, pliegue=k,
                                          tasa_aprendizaje=TASA_DESARROLLO, **ENTRENAMIENTO)
                m = correr_pliegue(f, cfg, p, salida=salida, dispositivo=dispositivo)
                filas.append({"variante": v, "pliegue": k, "semilla": s, **m})
    t = pd.DataFrame(filas)
    return t.groupby(["variante", "pliegue"], as_index=False)["mae"].mean()


def tasa(salida: Path, dispositivo=None) -> pd.DataFrame:
    """Las tres tasas con la semilla 0 y parada en k4; no predice el bloque externo."""
    from busqueda import ENTRENAMIENTO
    from correr import preparar_pliegue
    from datos import cargar_panel
    from entrenamiento import ConfigEntrenamiento, elegir_dispositivo, entrenar, fijar_semillas
    from salidas import actualizar_csv

    datos = preparar_pliegue(cargar_panel(), PLIEGUE_TASA)
    dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
    ruta = Path(salida) / "resultados" / "original_tasa.csv"
    for lr in TASAS:
        cfg = ConfigEntrenamiento(modelo=f"tasa_{NOMBRE}_lr{lr:g}", semilla=SEMILLA_TASA, pliegue=PLIEGUE_TASA,
                                  tasa_aprendizaje=lr, **ENTRENAMIENTO)
        fijar_semillas(cfg.semilla, cfg.determinismo_estricto)
        r = entrenar(construir_original(datos.dimensiones), cfg, datos.entrenamiento, datos.parada,
                     Path(salida) / "checkpoints" / "tasa", dispositivo)
        actualizar_csv(ruta, pd.DataFrame([{
            "modelo": NOMBRE, "tasa_aprendizaje": lr, "semilla": SEMILLA_TASA, "pliegue": PLIEGUE_TASA,
            "mae_parada": r.mejor_validacion, "mejor_epoca": r.mejor_epoca, "epocas": r.epocas,
            "segundos": r.segundos, "parametros": r.parametros, "gpu": r.sesiones[-1]["gpu"],
            "commit": r.sesiones[-1]["commit"]}]), clave=["modelo", "tasa_aprendizaje"])
    return pd.read_csv(ruta)


def elegir_tasa(t: pd.DataFrame) -> float:
    """Menor MAE de parada; en empate, la tasa menor. Exige las tres tasas."""
    if set(t["tasa_aprendizaje"]) != set(TASAS):
        raise ValueError("Faltan tasas: el presupuesto común son las tres.")
    return float(t.sort_values(["mae_parada", "tasa_aprendizaje"]).iloc[0]["tasa_aprendizaje"])


def definitiva(salida: Path, tasa_aprendizaje: float, semillas: list[int] = SEMILLAS_DEFINITIVAS,
               dispositivo=None) -> list:
    """Corre las semillas pendientes en 2025 y devuelve las que fallaron durante la evaluación."""
    from busqueda import ENTRENAMIENTO
    from correr import PLIEGUE_PRUEBA, PruebaYaEvaluada, correr_prueba
    from definitiva import corridas_pendientes, exigir_preregistro_e2
    from entrenamiento import ConfigEntrenamiento

    exigir_preregistro_e2(etiqueta=ETIQUETA)
    pendientes, fallidas = corridas_pendientes(salida, [NOMBRE], semillas)
    for _, s in pendientes:
        cfg = ConfigEntrenamiento(modelo=NOMBRE, semilla=s, pliegue=PLIEGUE_PRUEBA,
                                  tasa_aprendizaje=tasa_aprendizaje, **ENTRENAMIENTO)
        try:
            correr_prueba(fabrica(NOMBRE), cfg, salida=salida, dispositivo=dispositivo, confirmar=True)
        except PruebaYaEvaluada as e:
            print(e)
            fallidas.append((NOMBRE, s))
    return fallidas


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="paso", required=True)
    d = sub.add_parser("desarrollo")
    d.add_argument("--salida", type=Path, required=True)
    d.add_argument("--variantes", nargs="+", default=[NOMBRE])
    t = sub.add_parser("tasa")
    t.add_argument("--salida", type=Path, required=True)
    f = sub.add_parser("definitiva")
    f.add_argument("--salida", type=Path, required=True)
    f.add_argument("--tasa", type=float, required=True)
    f.add_argument("--confirmar", action="store_true")
    args = a.parse_args()
    if args.paso == "desarrollo":
        print(desarrollo(args.salida, args.variantes).to_string(index=False))
    elif args.paso == "tasa":
        print(f"Tasa elegida: {elegir_tasa(tasa(args.salida)):g}")
    else:
        if not args.confirmar:
            print("La definitiva evalúa 2025: agrega --confirmar.", file=sys.stderr)
            return 2
        fallidas = definitiva(args.salida, args.tasa)
        if fallidas:
            print(f"Consumieron su evaluación sin terminar: {fallidas}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
