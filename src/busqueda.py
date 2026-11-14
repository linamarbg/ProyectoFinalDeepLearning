"""Búsqueda aleatoria de hiperparámetros de los tres modelos base y de la referencia lineal.

Uso, en este orden:
    python src/busqueda.py --sortear              # fija las configuraciones; se hace una sola vez
    python src/busqueda.py --correr               # entrena; en Colab, con --salida "$DIR_SALIDA"
    python src/busqueda.py --elegir               # elige la mejor de cada modelo

Diseño de `literatura/modelos_seleccionados.md` y de la sección 5 del preregistro:

* 20 configuraciones por modelo, sorteadas sin reposición entre las 54 de su espacio, con una semilla.
  La referencia lineal solo busca la tasa de aprendizaje: sus 3 valores.
* Cada configuración se entrena en el pliegue k4 con una semilla y se califica con el MAE del bloque
  interno de parada temprana. El bloque externo de k4 no se toca: queda para el piloto.
* MAE como pérdida, Adam, lote de 512, máximo de 100 épocas y paciencia 10.

`--sortear` escribe `resultados/busqueda_configuraciones.csv` y se niega a cambiarlo: la lista se
fija antes de entrenar. `--correr` guarda una fila por configuración en
`resultados/busqueda_resultados.csv`; si la sesión se corta, volver a llamarlo salta lo terminado y
retoma el checkpoint de la configuración en curso. `--elegir` escribe
`resultados/busqueda_elegidas.csv`.
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
from pathlib import Path

import pandas as pd

from config import SALIDA
from correr import preparar_pliegue
from datos import cargar_panel
from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entorno, entrenar, fijar_semillas
from modelos import REFERENCIA_LINEAL, construir
from salidas import actualizar_csv

PLIEGUE_BUSQUEDA = 4
SEMILLA_BUSQUEDA = 0     # sorteo de configuraciones y entrenamiento de cada una
CONFIGURACIONES_POR_MODELO = 20
ENTRENAMIENTO = dict(tamano_lote=512, max_epocas=100, paciencia=10, perdida="mae")

TASAS = [1e-4, 3e-4, 1e-3]
ABANDONOS = [0.0, 0.1, 0.3]
ESPACIOS = {
    "mlp": {"unidades": [32, 64, 128], "capas": [2, 3], "abandono": ABANDONOS, "tasa_aprendizaje": TASAS},
    "lstm": {"unidades": [32, 64, 128], "capas": [1, 2], "abandono": ABANDONOS, "tasa_aprendizaje": TASAS},
    "cnn": {"unidades": [32, 64, 128], "capas": [2, 3], "abandono": ABANDONOS, "tasa_aprendizaje": TASAS},
}
COLUMNAS = ["modelo", "configuracion", "unidades", "capas", "abandono", "tasa_aprendizaje"]


def combinaciones(modelo: str) -> list[dict]:
    """Todas las combinaciones del espacio de un modelo, en un orden fijo."""
    espacio = ESPACIOS[modelo]
    return [dict(zip(espacio, valores)) for valores in itertools.product(*espacio.values())]


def sortear(n: int = CONFIGURACIONES_POR_MODELO, semilla: int = SEMILLA_BUSQUEDA) -> pd.DataFrame:
    """Elige `n` combinaciones sin reposición por modelo, más las 3 tasas de la referencia lineal.

    Cada modelo usa su propio generador, sembrado con la semilla y su nombre, así que agregar o quitar
    un modelo no cambia el sorteo de los demás.
    """
    filas = []
    for modelo in ESPACIOS:
        todas = combinaciones(modelo)
        elegidas = sorted(random.Random(f"{semilla}-{modelo}").sample(range(len(todas)), n))
        for i, k in enumerate(elegidas, start=1):
            filas.append({"modelo": modelo, "configuracion": f"c{i:02d}", **todas[k]})
    for i, tasa in enumerate(TASAS, start=1):
        filas.append({"modelo": REFERENCIA_LINEAL, "configuracion": f"c{i:02d}", "unidades": None,
                      "capas": None, "abandono": 0.0, "tasa_aprendizaje": tasa})
    tabla = pd.DataFrame(filas, columns=COLUMNAS)
    return tabla.astype({"unidades": "Int64", "capas": "Int64"})


def fijar_lista(ruta: Path) -> pd.DataFrame:
    """Escribe la lista sorteada. Si ya existe, exige que sea idéntica en vez de reemplazarla."""
    lista = sortear()
    if ruta.exists():
        guardada = pd.read_csv(ruta)
        if not guardada.equals(pd.read_csv(_a_csv(lista))):
            raise ValueError(f"{ruta} ya existe y es distinta: la lista de configuraciones no se cambia.")
        return guardada
    ruta.parent.mkdir(parents=True, exist_ok=True)
    lista.to_csv(ruta, index=False)
    return lista


def _a_csv(tabla: pd.DataFrame):
    from io import StringIO
    texto = StringIO()
    tabla.to_csv(texto, index=False)
    texto.seek(0)
    return texto


def _entero(valor) -> int | None:
    return None if pd.isna(valor) else int(valor)


def correr(lista: pd.DataFrame, p: pd.DataFrame, salida: Path, modelos: list[str] | None = None,
           dispositivo=None) -> pd.DataFrame:
    """Entrena las configuraciones que falten y devuelve la tabla de resultados.

    Solo usa el entrenamiento interno y el bloque de parada de k4; nunca predice el bloque externo.
    """
    resultados = Path(salida) / "resultados" / "busqueda_resultados.csv"
    hechas = set()
    if resultados.exists():
        previas = pd.read_csv(resultados)
        hechas = set(zip(previas["modelo"], previas["configuracion"]))
    pendientes = lista[[(m, c) not in hechas for m, c in zip(lista["modelo"], lista["configuracion"])]]
    if modelos:
        pendientes = pendientes[pendientes["modelo"].isin(modelos)]
    if pendientes.empty:
        return pd.read_csv(resultados)

    datos = preparar_pliegue(p, PLIEGUE_BUSQUEDA)
    dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
    for f in pendientes.itertuples():
        cfg = ConfigEntrenamiento(modelo=f"busqueda_{f.modelo}_{f.configuracion}", semilla=SEMILLA_BUSQUEDA,
                                  pliegue=PLIEGUE_BUSQUEDA, tasa_aprendizaje=float(f.tasa_aprendizaje),
                                  **ENTRENAMIENTO)
        fijar_semillas(cfg.semilla, cfg.determinismo_estricto)
        modelo = construir(f.modelo, datos.dimensiones, _entero(f.unidades), _entero(f.capas), float(f.abandono))
        r = entrenar(modelo, cfg, datos.entrenamiento, datos.parada,
                     Path(salida) / "checkpoints" / "busqueda", dispositivo)
        sesion = r.sesiones[-1]
        actualizar_csv(resultados, pd.DataFrame([{
            **{c: getattr(f, c) for c in COLUMNAS}, "parametros": contar_parametros(modelo),
            "epocas": r.epocas, "mejor_epoca": r.mejor_epoca, "mae_parada": r.mejor_validacion,
            "segundos": r.segundos, "gpu": sesion["gpu"], "commit": sesion["commit"],
        }]), clave=["modelo", "configuracion"])
        print(f"{f.modelo} {f.configuracion}: MAE de parada {r.mejor_validacion:.4f} en la época "
              f"{r.mejor_epoca} de {r.epocas} ({r.segundos / 60:.1f} min)")
    return pd.read_csv(resultados)


def elegir(resultados: pd.DataFrame, lista: pd.DataFrame) -> pd.DataFrame:
    """La configuración de menor MAE de parada de cada modelo; un empate lo gana la de menos parámetros.

    Raises
    ------
    ValueError
        Si a algún modelo le faltan configuraciones por correr.
    """
    faltan = lista.merge(resultados[["modelo", "configuracion"]], how="left", indicator=True)
    faltan = faltan[faltan["_merge"] == "left_only"]
    if len(faltan):
        raise ValueError(f"Faltan {len(faltan)} configuraciones: {faltan['modelo'].value_counts().to_dict()}")
    orden = resultados.sort_values(["modelo", "mae_parada", "parametros"])
    return orden.groupby("modelo", sort=False).head(1).reset_index(drop=True)


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    accion = args.add_mutually_exclusive_group(required=True)
    accion.add_argument("--sortear", action="store_true")
    accion.add_argument("--correr", action="store_true")
    accion.add_argument("--elegir", action="store_true")
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--lista", type=Path, default=Path(__file__).resolve().parents[1] / "resultados" /
                      "busqueda_configuraciones.csv")
    args.add_argument("--modelos", help="separados por comas; por defecto, todos")
    a = args.parse_args()

    if a.sortear:
        lista = fijar_lista(a.lista)
        print(lista.groupby("modelo").size().to_string())
        return 0
    lista = pd.read_csv(a.lista)
    if a.correr:
        print("Entorno:", entorno())
        correr(lista, cargar_panel(), a.salida, a.modelos.split(",") if a.modelos else None)
        return 0
    elegidas = elegir(pd.read_csv(a.salida / "resultados" / "busqueda_resultados.csv"), lista)
    destino = a.salida / "resultados" / "busqueda_elegidas.csv"
    elegidas.to_csv(destino, index=False)
    with pd.option_context("display.width", 160):
        print(elegidas.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
