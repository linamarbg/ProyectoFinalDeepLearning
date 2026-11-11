"""Deja los datos del proyecto en datos/ y verifica su SHA-256.

Uso, con una de las dos rutas:

    python3 src/descargar_datos.py --desde CARPETA
    python3 src/descargar_datos.py --dane --python RUTA_AL_PYTHON

`--desde` copia los archivos de una carpeta privada; en Colab, la de Drive de los autores. `--dane`
arma el panel desde los microdatos públicos de SIPSA-A: descarga los 18 ZIP del catálogo 697 del
DANE (unos 1,8 GB) y corre los scripts del Entregable 1 que están en `src/armado_panel/`. Esos
scripts necesitan las versiones de `src/armado_panel/requirements.txt`; `--python` es el intérprete
de un entorno con ellas. Con esas versiones, el panel sale idéntico byte a byte al de los autores.

El panel armado no se publica: las condiciones del catálogo del DANE piden su visto bueno escrito
para poner los datos a disposición de múltiples usuarios.

Este script solo usa la biblioteca estándar. Si un archivo ya existe con el hash correcto, no lo
toca. Un archivo cuyo hash no coincide nunca queda en datos/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "datos"
ARMADO = Path(__file__).resolve().parent / "armado_panel"
ZIPS = DESTINO / "dane_zips"

# Nombre del archivo -> SHA-256 esperado.
ARCHIVOS = {
    "panel_corredores.parquet": "30ead68472fc5718bf4c2a308db8e854a3f1329923c6f55adb6194da6b54b93d",
    # Municipios y coordenadas (datos.gov.co, CC BY-SA 4.0): src/datos.py los usa para los vecinos.
    "divipola_municipios.csv": "56f42b7cb97049ce52ee86e86b1393df0025aa1b1aec32b2b09f4b6acd5e1221",
}

# Identificadores de descarga del catálogo 697, los mismos de `armado_panel/01_descarga_consolidacion.py`.
DESCARGAS_DANE = [20281, 20282, 20283, 20284, 20285, 20286, 20536, 21267, 21418, 22198, 22886, 23116,
                  23637, 23638, 23771, 24171, 24294, 24413]
URL_DANE = "https://microdatos.dane.gov.co/index.php/catalog/697/download/{}"


def sha256(ruta: Path) -> str:
    """Calcula el SHA-256 de un archivo sin cargarlo completo en memoria."""
    resumen = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            resumen.update(bloque)
    return resumen.hexdigest()


def _bajar(url: str, salida: Path) -> None:
    """Baja una URL. Si Python no tiene certificados, como puede pasar en macOS, usa curl."""
    try:
        with urllib.request.urlopen(url) as respuesta, salida.open("wb") as archivo:
            shutil.copyfileobj(respuesta, archivo)
    except urllib.error.URLError as error:
        if "CERTIFICATE_VERIFY_FAILED" not in str(error):
            raise
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(salida)], check=True)


def instalar(origen: Path, nombre: str, esperado: str, destino: Path = DESTINO) -> Path:
    """Copia `origen` a `destino/nombre` solo si su SHA-256 es el esperado, y devuelve la ruta final.

    Raises
    ------
    FileNotFoundError
        Si `origen` no existe.
    ValueError
        Si el hash no coincide. En ese caso no queda nada en `destino`.
    """
    final = destino / nombre
    if final.exists() and sha256(final) == esperado:
        print(f"{nombre}: ya estaba, hash correcto")
        return final
    if not origen.exists():
        raise FileNotFoundError(f"{nombre}: no está en {origen.parent}")

    destino.mkdir(parents=True, exist_ok=True)
    descriptor, temporal = tempfile.mkstemp(dir=destino, prefix=f".{nombre}.")
    os.close(descriptor)
    temporal = Path(temporal)
    try:
        shutil.copyfile(origen, temporal)
        obtenido = sha256(temporal)
        if obtenido != esperado:
            raise ValueError(f"{nombre}: hash incorrecto. Esperado {esperado}, obtenido {obtenido}")
        temporal.replace(final)
    finally:
        temporal.unlink(missing_ok=True)
    print(f"{nombre}: copiado, hash correcto")
    return final


def desde_carpeta(carpeta: Path, destino: Path = DESTINO) -> None:
    """Copia y verifica todos los archivos de `ARCHIVOS` desde `carpeta`."""
    for nombre, esperado in ARCHIVOS.items():
        instalar(carpeta / nombre, nombre, esperado, destino)


def bajar_zips_dane(carpeta: Path = ZIPS) -> None:
    """Descarga los ZIP del catálogo 697 que falten y comprueba que cada uno sea un ZIP válido."""
    carpeta.mkdir(parents=True, exist_ok=True)
    for ident in DESCARGAS_DANE:
        final = carpeta / f"{ident}.zip"
        if final.exists() and zipfile.is_zipfile(final):
            continue
        print(f"Descargando {ident} del DANE")
        temporal = carpeta / f".{ident}.zip.parcial"
        try:
            _bajar(URL_DANE.format(ident), temporal)
            if not zipfile.is_zipfile(temporal):
                raise ValueError(f"{ident}: el DANE no devolvió un ZIP")
            temporal.replace(final)
        finally:
            temporal.unlink(missing_ok=True)


def preparar_armado(trabajo: Path) -> None:
    """Arma en `trabajo` la estructura de carpetas que esperan los scripts del Entregable 1.

    Los scripts se copian sin cambios: calculan sus rutas como `<trabajo>/data/...`.
    """
    (trabajo / "src").mkdir(parents=True)
    (trabajo / "data" / "raw").mkdir(parents=True)
    for script in ("01_descarga_consolidacion.py", "02_construir_panel.py"):
        shutil.copyfile(ARMADO / script, trabajo / "src" / script)
    for tabla in ("divipola_municipios.csv", "pdet_municipios.csv"):
        shutil.copyfile(ARMADO / "raw" / tabla, trabajo / "data" / "raw" / tabla)


def desde_dane(python: str, destino: Path = DESTINO, zips: Path = ZIPS) -> None:
    """Descarga los microdatos, arma el panel con los scripts del Entregable 1 y lo verifica.

    Raises
    ------
    ValueError
        Si el panel armado no tiene el hash esperado, por ejemplo con otras versiones de pandas.
    """
    bajar_zips_dane(zips)
    destino.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destino, prefix=".armado_") as carpeta:
        trabajo = Path(carpeta)
        preparar_armado(trabajo)
        subprocess.run([python, "-I", "src/01_descarga_consolidacion.py", "--zips", str(zips)],
                       cwd=trabajo, check=True)
        subprocess.run([python, "-I", "src/02_construir_panel.py"], cwd=trabajo, check=True)
        nombre = "panel_corredores.parquet"
        try:
            instalar(trabajo / "data" / "processed" / nombre, nombre, ARCHIVOS[nombre], destino)
        except ValueError as error:
            raise ValueError(f"{error}. Usa un entorno con src/armado_panel/requirements.txt.") from None
    nombre = "divipola_municipios.csv"
    instalar(ARMADO / "raw" / nombre, nombre, ARCHIVOS[nombre], destino)


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ruta = args.add_mutually_exclusive_group(required=True)
    ruta.add_argument("--desde", type=Path, help="carpeta privada con los archivos, por ejemplo la de Drive")
    ruta.add_argument("--dane", action="store_true", help="armar el panel desde los microdatos del DANE")
    args.add_argument("--python", default=sys.executable,
                      help="intérprete con src/armado_panel/requirements.txt, para --dane")
    a = args.parse_args()
    if a.desde:
        desde_carpeta(a.desde)
    else:
        desde_dane(a.python)
    return 0


if __name__ == "__main__":
    sys.exit(main())
