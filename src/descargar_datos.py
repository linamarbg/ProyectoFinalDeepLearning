"""Descarga los datos del proyecto a datos/ y verifica su SHA-256.

Uso:
    python3 src/descargar_datos.py

Solo usa la biblioteca estándar. Si un archivo ya existe con el hash correcto, no lo descarga de
nuevo. Un archivo cuyo hash no coincide nunca queda en datos/.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/linamarbg/Entregable3MachineLearningProject/raw/main/data/raw"

# Nombre del archivo -> SHA-256 esperado.
ARCHIVOS = {
    "panel_corredores.parquet": "30ead68472fc5718bf4c2a308db8e854a3f1329923c6f55adb6194da6b54b93d",
    # Municipios y coordenadas: src/datos.py del proyecto anterior los usa para calcular los vecinos.
    "divipola_municipios.csv": "56f42b7cb97049ce52ee86e86b1393df0025aa1b1aec32b2b09f4b6acd5e1221",
}

DESTINO = Path(__file__).resolve().parents[1] / "datos"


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
        subprocess.run(["curl", "-fsSL", url, "-o", str(salida)], check=True)


def descargar(nombre: str, esperado: str, destino: Path = DESTINO, base_url: str = BASE_URL) -> Path:
    """Deja un archivo verificado en `destino` y devuelve su ruta.

    Raises
    ------
    ValueError
        Si el hash de lo descargado no coincide con el esperado.
    """
    final = destino / nombre
    if final.exists() and sha256(final) == esperado:
        print(f"{nombre}: ya estaba, hash correcto")
        return final

    destino.mkdir(parents=True, exist_ok=True)
    descriptor, temporal = tempfile.mkstemp(dir=destino, prefix=f".{nombre}.")
    os.close(descriptor)
    temporal = Path(temporal)
    try:
        _bajar(f"{base_url}/{nombre}", temporal)
        obtenido = sha256(temporal)
        if obtenido != esperado:
            raise ValueError(f"{nombre}: hash incorrecto. Esperado {esperado}, obtenido {obtenido}")
        temporal.replace(final)
    finally:
        temporal.unlink(missing_ok=True)
    print(f"{nombre}: descargado, hash correcto")
    return final


def main() -> int:
    for nombre, esperado in ARCHIVOS.items():
        descargar(nombre, esperado)
    return 0


if __name__ == "__main__":
    sys.exit(main())
