"""Descarga y lectura de los tres conjuntos adicionales del Entregable 3.

Elegidos el 2026-11-25, antes de correr cualquier modelo en ellos (preregistro en
`preregistro/conjuntos_adicionales.md`):

* M4 semanal: Monash Time Series Forecasting Repository, Zenodo 10.5281/zenodo.4656522, versión 3,
  CC BY 4.0. 359 series de varios dominios.
* Dominick semanal: mismo repositorio, Zenodo 10.5281/zenodo.4654802, versión 2, CC BY 4.0. Ganancia
  semanal de cada producto (SKU) de una cadena de supermercados; tiene valores negativos (pérdidas).
* ILINet por estado: porcentaje de consultas por enfermedad tipo influenza (ILI sin ponderar) de los
  CDC, servido por la API Epidata de Delphi (endpoint `fluview`). Licencia declarada por Delphi:
  «Publicly Accessible US Government». Desde la semana epidemiológica 2010w40, porque antes los
  valores por estado son imputados y no públicos.

Los datos quedan en `datos/adicionales/` (fuera del repositorio). La selección de series sigue reglas
fijadas antes de ver resultados y escribe `resultados/conjuntos_adicionales/seleccion_{conjunto}.csv`
con cada serie, su largo, si entra y por qué (en Dominick, solo las que entran). Uso:
    python src/conjuntos_adicionales.py descargar
    python src/conjuntos_adicionales.py descargar --ilinet-desde RUTA/ilinet_estados.csv   # en Colab
    python src/conjuntos_adicionales.py seleccionar
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATOS, RAIZ

CARPETA = DATOS / "adicionales"
RESULTADOS = RAIZ / "resultados" / "conjuntos_adicionales"
CONJUNTOS = ("m4_semanal", "dominick", "ilinet")

# Reglas de selección (preregistro/conjuntos_adicionales.md, sección 3).
MIN_SEMANAS = 300          # 52 de prueba + 8 de hueco + 52 de validación + 8 de hueco + historia
N_DOMINICK = 2000          # muestra de las series elegibles de Dominick
SEMILLA_DOMINICK = 20261125

ZENODO = {
    "m4_semanal": {"registro": 4656522, "archivo": "m4_weekly_dataset.zip",
                   "md5": "7578a670dbcdaaf519aa01b3836f64d5",
                   "sha256": "5144147e7e02830f6afb9543e798a06caa9e7dc10db00cc7502af23a51f45942"},
    "dominick": {"registro": 4654802, "archivo": "dominick_dataset.zip",
                 "md5": "c84cefdce4775399b5eff23085c15013",
                 "sha256": "3025a5e6abc152b700b13cc84d9056c99398651e508803b20f2fe76156f7bd96"},
}

EPIDATA = "https://api.delphi.cmu.edu/epidata/fluview/"
SEMANA_INICIO_ILI = 201040
SEMANA_FIN_ILI = 202552
# Versión preregistrada: las publicaciones hasta la semana 2026w45. La API devuelve siempre la última
# revisión, así que en Colab se copia este archivo desde Drive en vez de volver a consultarla.
ILINET_SHA256 = "305df829075c1e4bbaf7ccb16b08a71d079819dc2d8d75d68bf8c2703972ae2e"
ESTADOS = ("ak al ar az ca co ct dc de fl ga hi ia id il in ks ky la ma md me mi mn mo ms mt nc nd ne "
           "nh nj nm nv ny oh ok or pa ri sc sd tn tx ut va vt wa wi wv wy").split()


def _curl(url: str, destino: Path | None = None) -> bytes:
    """curl usa los certificados del sistema; urllib falla detrás de algunos proxies."""
    args = ["curl", "-sSfL", url] + (["-o", str(destino)] if destino else [])
    return subprocess.run(args, check=True, capture_output=True).stdout


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar_zenodo(nombre: str) -> Path:
    z = ZENODO[nombre]
    destino = CARPETA / nombre / z["archivo"]
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not destino.exists():
        url = f"https://zenodo.org/api/records/{z['registro']}/files/{z['archivo']}/content"
        _curl(url, destino)
    if sha256(destino) != z["sha256"]:
        raise ValueError(f"{destino}: el hash no coincide con el preregistrado.")
    with zipfile.ZipFile(destino) as f:
        f.extractall(destino.parent)
    return destino.parent


def copiar_ilinet(origen: Path) -> Path:
    """Copia la versión preregistrada de ILINet y verifica su hash."""
    import shutil
    destino = CARPETA / "ilinet"
    destino.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(origen, destino / "ilinet_estados.csv")
    if sha256(destino / "ilinet_estados.csv") != ILINET_SHA256:
        raise ValueError(f"{origen}: no es la versión preregistrada de ILINet.")
    return destino


def descargar_ilinet() -> Path:
    """Una consulta por estado; guarda la última versión publicada de cada semana."""
    destino = CARPETA / "ilinet"
    destino.mkdir(parents=True, exist_ok=True)
    filas = []
    for e in ESTADOS:
        url = f"{EPIDATA}?regions={e}&epiweeks={SEMANA_INICIO_ILI}-{SEMANA_FIN_ILI}"
        d = json.loads(_curl(url))
        if d["result"] != 1:
            print(f"{e}: {d['message']}")
            continue
        filas += d["epidata"]
        time.sleep(1)
    df = pd.DataFrame(filas)[["region", "epiweek", "issue", "release_date", "num_ili", "num_patients",
                              "num_providers", "ili"]]
    df.sort_values(["region", "epiweek"]).to_csv(destino / "ilinet_estados.csv", index=False)
    return destino


def leer_tsf(ruta: Path) -> pd.DataFrame:
    """Formato .tsf de Monash: una serie por línea, `nombre:[inicio:]v1,v2,...`; '?' es faltante."""
    filas, datos = [], False
    with open(ruta, encoding="latin-1") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            if linea.lower() == "@data":
                datos = True
                continue
            if not datos:
                continue
            partes = linea.split(":")
            nombre, valores = partes[0], partes[-1]
            inicio = partes[1] if len(partes) > 2 else None
            v = np.array([np.nan if x == "?" else float(x) for x in valores.split(",")])
            filas.append({"serie": nombre, "inicio": inicio, "largo": len(v), "valores": v})
    return pd.DataFrame(filas)


def semanas_epi(d: pd.DataFrame) -> list[int]:
    """Calendario completo de semanas epidemiológicas: la unión de las de todos los estados."""
    return sorted(d["epiweek"].unique())


def series(nombre: str) -> pd.DataFrame:
    """Una fila por serie: `serie`, `inicio` (fecha o semana epidemiológica, si la hay) y `valores`.

    En ILINet cada estado se reindexa al calendario completo entre su primera y su última semana
    reportada: una semana intermedia sin reporte queda como faltante, no se rellena.
    """
    if nombre in ZENODO:
        archivo = ZENODO[nombre]["archivo"].replace(".zip", ".tsf")
        return leer_tsf(CARPETA / nombre / archivo)[["serie", "inicio", "valores"]]
    if nombre != "ilinet":
        raise ValueError(f"Conjunto desconocido: {nombre}.")
    d = pd.read_csv(CARPETA / "ilinet" / "ilinet_estados.csv")
    calendario = semanas_epi(d)
    filas = []
    for region, g in d.groupby("region"):
        s = g.set_index("epiweek")["ili"]
        s = s.reindex([w for w in calendario if s.index.min() <= w <= s.index.max()])
        filas.append({"serie": region, "inicio": int(s.index[0]), "valores": s.to_numpy(dtype=float)})
    return pd.DataFrame(filas)


def seleccionar(nombre: str, s: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aplica las reglas preregistradas. Devuelve una fila por serie con `incluida` y `motivo`.

    Reglas, en orden:
    1. Al menos MIN_SEMANAS semanas (con faltantes incluidos en el largo).
    2. Sin valores negativos: el objetivo es log1p de una razón no negativa.
    3. Solo Dominick: muestra simple de N_DOMINICK series elegibles con SEMILLA_DOMINICK.
    """
    s = series(nombre) if s is None else s
    largo = s["valores"].map(len)
    negativos = s["valores"].map(lambda v: bool(np.nanmin(v) < 0))
    faltantes = s["valores"].map(lambda v: int(np.isnan(v).sum()))
    ceros = s["valores"].map(lambda v: float(np.mean(v[~np.isnan(v)] == 0)))
    motivo = np.where(largo < MIN_SEMANAS, f"menos de {MIN_SEMANAS} semanas",
                      np.where(negativos, "valores negativos", ""))
    r = pd.DataFrame({"serie": s["serie"], "largo": largo, "faltantes": faltantes,
                      "frac_ceros": ceros, "negativos": negativos, "motivo": motivo})
    elegible = r["motivo"] == ""
    if nombre == "dominick" and elegible.sum() > N_DOMINICK:
        rng = np.random.default_rng(SEMILLA_DOMINICK)
        elegidas = rng.choice(np.flatnonzero(elegible), size=N_DOMINICK, replace=False)
        fuera = elegible.copy()
        fuera.iloc[elegidas] = False
        r.loc[fuera, "motivo"] = "fuera de la muestra"
    r["incluida"] = r["motivo"] == ""
    return r


def resumen_principal() -> dict:
    """Las mismas cifras para el panel SIPSA, solo con el entrenamiento (sin mirar 2025)."""
    from config import FIN_TRAIN, PANEL
    p = pd.read_parquet(PANEL, columns=["mercado", "cod_mpio", "semana", "semana_t1", "tasa_t1"])
    t = p[p["semana_t1"] <= FIN_TRAIN]
    c = t.groupby(["mercado", "cod_mpio"]).size()
    return {"series": int(len(c)), "filas": int(len(t)), "semanas_calendario": int(t["semana"].nunique()),
            "filas_por_serie_mediana": float(c.median()),
            "frac_objetivo_cero_o_faltante": float((t["tasa_t1"].fillna(0) == 0).mean())}


def main() -> int:
    orden = sys.argv[1:]
    if orden[:1] == ["descargar"]:
        for n in ZENODO:
            print(n, descargar_zenodo(n))
        if orden[1:2] == ["--ilinet-desde"] and len(orden) == 3:
            d = copiar_ilinet(Path(orden[2]))
        elif len(orden) == 1:
            d = descargar_ilinet()
        else:
            print(__doc__)
            return 2
        h = sha256(d / "ilinet_estados.csv")
        print("ilinet", d, h, "(versión preregistrada)" if h == ILINET_SHA256 else "(VERSIÓN DISTINTA)")
        return 0
    if orden == ["seleccionar"]:
        RESULTADOS.mkdir(parents=True, exist_ok=True)
        resumen = {}
        for n in CONJUNTOS:
            r = seleccionar(n)
            # Dominick tiene 115.704 series: se guardan solo las elegidas; los motivos van en el resumen.
            (r[r["incluida"]] if n == "dominick" else r).to_csv(RESULTADOS / f"seleccion_{n}.csv", index=False)
            i = r[r["incluida"]]
            resumen[n] = {"series": len(r), "incluidas": len(i),
                          "motivos": r["motivo"].replace("", "incluida").value_counts().to_dict(),
                          "largo_min": int(i["largo"].min()), "largo_mediana": float(i["largo"].median()),
                          "largo_max": int(i["largo"].max()), "semanas_incluidas": int(i["largo"].sum()),
                          "frac_ceros_media": float(i["frac_ceros"].mean()),
                          "faltantes": int(i["faltantes"].sum())}
        resumen["sipsa_entrenamiento"] = resumen_principal()
        (RESULTADOS / "resumen_seleccion.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
        print(json.dumps(resumen, indent=2, ensure_ascii=False))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
