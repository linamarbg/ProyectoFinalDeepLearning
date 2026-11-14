"""Arma literatura/tamizaje_lina.csv a partir de las exportaciones de WoS e IEEE Xplore.

Uso:
    python3 literatura/preparar_tamizaje_lina.py

Quita duplicados por DOI y por título normalizado, sin tomar ninguna decisión: las columnas de
decisión quedan vacías para que Lina las llene. Si el archivo ya existe, no lo toca, para no borrar
decisiones. También escribe literatura/tamizaje_lina_conteos.json, con las cifras para el diagrama
PRISMA.

Las columnas son las de literatura/tamizaje_camilo.csv, más `publicacion` y `resumen` para poder leer.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

CARPETA = Path(__file__).resolve().parent
WOS = CARPETA / "registros" / "wos_2026-11-07_W1.txt"
IEEE = CARPETA / "registros" / "ieee_2026-11-07_I1.csv"
SALIDA = CARPETA / "tamizaje_lina.csv"
CONTEOS = CARPETA / "tamizaje_lina_conteos.json"
ANIO_MIN, ANIO_MAX = 2018, 2026   # filtro propuesto, pendiente de acordar con Camilo

COLUMNAS = ["id_registro", "id_busqueda", "fuente", "doi", "titulo", "anio", "etapa", "decision",
            "criterio", "nota", "fecha_decision", "nivel_texto_completo", "familias_resumen",
            "publicacion", "resumen"]


def normalizar_doi(doi: object) -> str:
    """Deja un DOI en minúsculas y sin prefijo de URL. Devuelve '' si no hay."""
    if pd.isna(doi):
        return ""
    texto = str(doi).strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", texto)


def normalizar_titulo(titulo: object) -> str:
    """Deja un título solo con letras y números en minúscula, para comparar."""
    if pd.isna(titulo):
        return ""
    sin_tildes = unicodedata.normalize("NFKD", str(titulo)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", sin_tildes.lower())


def leer_wos(ruta: Path = WOS) -> pd.DataFrame:
    """Lee la exportación de WoS y la lleva a las columnas comunes."""
    t = pd.read_csv(ruta, sep="\t", encoding="utf-8-sig", index_col=False, dtype=str, quoting=3)
    return pd.DataFrame({"id_busqueda": "W1", "fuente": "WoS", "doi": t["DI"], "titulo": t["TI"],
                         "anio": t["PY"], "publicacion": t["SO"], "resumen": t["AB"]})


def leer_ieee(ruta: Path = IEEE) -> pd.DataFrame:
    """Lee la exportación de IEEE Xplore y la lleva a las columnas comunes."""
    t = pd.read_csv(ruta, dtype=str)
    return pd.DataFrame({"id_busqueda": "I1", "fuente": "IEEE Xplore", "doi": t["DOI"],
                         "titulo": t["Document Title"], "anio": t["Publication Year"],
                         "publicacion": t["Publication Title"], "resumen": t["Abstract"]})


def quitar_duplicados(registros: pd.DataFrame) -> pd.DataFrame:
    """Une los registros que comparten DOI o título normalizado y conserva el primero.

    La fila que queda lista en `id_busqueda` y `fuente` todas las búsquedas donde apareció.
    """
    t = registros.reset_index(drop=True).copy()
    t["_doi"] = t["doi"].map(normalizar_doi)
    t["_titulo"] = t["titulo"].map(normalizar_titulo)

    # Unión de grupos: dos filas van juntas si coinciden en DOI o en título.
    grupo = list(range(len(t)))

    def raiz(i: int) -> int:
        while grupo[i] != i:
            grupo[i] = grupo[grupo[i]]
            i = grupo[i]
        return i

    for columna in ("_doi", "_titulo"):
        vistos: dict[str, int] = {}
        for i, valor in enumerate(t[columna]):
            if not valor:
                continue
            if valor in vistos:
                grupo[raiz(i)] = raiz(vistos[valor])
            else:
                vistos[valor] = i
    t["_grupo"] = [raiz(i) for i in range(len(t))]

    filas = []
    for _, g in t.groupby("_grupo", sort=True):
        primera = g.iloc[0].to_dict()
        primera["id_busqueda"] = ";".join(dict.fromkeys(g["id_busqueda"]))
        primera["fuente"] = ";".join(dict.fromkeys(g["fuente"]))
        # Si la primera no trae DOI o resumen y otra sí, se conserva el dato.
        for c in ("doi", "resumen"):
            if pd.isna(primera[c]):
                disponibles = g[c].dropna()
                if len(disponibles):
                    primera[c] = disponibles.iloc[0]
        filas.append(primera)
    return pd.DataFrame(filas).drop(columns=["_doi", "_titulo", "_grupo"]).reset_index(drop=True)


def main() -> int:
    if SALIDA.exists():
        print(f"{SALIDA.name} ya existe: no lo toco para no borrar decisiones.")
        return 1
    wos, ieee = leer_wos(), leer_ieee()
    unicos = quitar_duplicados(pd.concat([wos, ieee], ignore_index=True))
    unicos.insert(0, "id_registro", [f"L{i + 1:04d}" for i in range(len(unicos))])
    unicos["etapa"] = "titulo_resumen"
    for c in ("decision", "criterio", "nota", "fecha_decision", "nivel_texto_completo", "familias_resumen"):
        unicos[c] = ""
    unicos[COLUMNAS].to_csv(SALIDA, index=False, encoding="utf-8")

    anios = pd.to_numeric(unicos["anio"], errors="coerce")
    conteos = {
        "identificados": {"W1_wos": len(wos), "I1_ieee": len(ieee)},
        "duplicados_quitados": len(wos) + len(ieee) - len(unicos),
        "unicos": len(unicos),
        "en_ambas_bases": int(unicos["id_busqueda"].str.contains(";").sum()),
        "unicos_en_periodo": {"desde": ANIO_MIN, "hasta": ANIO_MAX,
                              "registros": int(anios.between(ANIO_MIN, ANIO_MAX).sum())},
        "sin_anio": int(anios.isna().sum()),
        "sin_resumen": int(unicos["resumen"].isna().sum()),
        "sin_doi": int(unicos["doi"].isna().sum()),
    }
    CONTEOS.write_text(json.dumps(conteos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(conteos, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
