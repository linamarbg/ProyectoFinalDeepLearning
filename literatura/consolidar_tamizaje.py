"""Une los tamizajes de Lina y de Camilo en un solo conjunto de estudios, con el filtro acordado.

Uso:
    python3 literatura/consolidar_tamizaje.py --camilo tamizaje_camilo.csv --scopus scopus_S1.csv

Aplica el filtro 2018-2026 a las cuatro bases y resuelve los desacuerdos con
`resolucion_desacuerdos.csv`. No cambia `tamizaje_lina.csv` ni los archivos de Camilo.

Escribe `tamizaje_conjunto.csv`, con una fila por estudio único, y
`tamizaje_conjunto_conteos.json`, con las cifras para el diagrama PRISMA.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from comparar_tamizajes import acuerdo, emparejar
from preparar_tamizaje_lina import normalizar_titulo
from sugerir_tamizaje import _metadatos

CARPETA = Path(__file__).resolve().parent
DESDE, HASTA = 2018, 2026
FUERA = "fuera_de_periodo"
CRITERIOS = {"E1", "E2", "E3", "E4", "E5"}


def en_periodo(anio: str) -> bool:
    return DESDE <= int(anio) <= HASTA


def validar_resolucion(comun: pd.DataFrame, resolucion: pd.DataFrame) -> None:
    """Exige una resolución válida para cada desacuerdo dentro del período, y ninguna más.

    Raises
    ------
    ValueError
        Si falta o sobra alguna, si hay repetidas o si una decisión es inválida.
    """
    esperados = set(comun.loc[~comun["coinciden"] & comun["en_periodo_final"], "id_lina"])
    if not resolucion["id_lina"].is_unique:
        raise ValueError("Hay desacuerdos con más de una resolución.")
    ids = set(resolucion["id_lina"])
    if ids != esperados:
        raise ValueError(f"Faltan {sorted(esperados - ids)[:5]}; sobran {sorted(ids - esperados)[:5]}.")
    malas = resolucion[~resolucion["decision_resuelta"].isin(["incluir", "excluir"])
                       | ((resolucion["decision_resuelta"] == "excluir") & ~resolucion["criterio_resuelto"].isin(CRITERIOS))
                       | ((resolucion["decision_resuelta"] == "incluir") & (resolucion["criterio_resuelto"] != ""))
                       | (resolucion["razon"].str.strip() == "")]
    if len(malas):
        raise ValueError(f"Resoluciones inválidas: {malas['id_lina'].tolist()[:5]}")


def consolidar(lina: pd.DataFrame, camilo: pd.DataFrame, resolucion: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve el conjunto de estudios únicos y la tabla de estudios comunes.

    En un estudio común manda el año de Camilo (Scopus). Si ambos excluyen, se conserva el criterio
    de Camilo por convención: eso solo cambia el reparto de las exclusiones por criterio. Ninguno de
    los dos tamizajes es lectura humana registro por registro. Un `dudoso` de Camilo pasa como incluido.
    """
    base = camilo[camilo["criterio"] != "E6"].set_index("id_registro", drop=False)
    comun = emparejar(lina, camilo)
    comun["anio_final"] = comun["id_camilo"].map(base["anio"])
    comun["en_periodo_final"] = comun["anio_final"].map(en_periodo)
    validar_resolucion(comun, resolucion)
    res = resolucion.set_index("id_lina")
    pares = comun.set_index("id_lina")

    filas = []
    for r in lina.itertuples():
        if r.id_registro in pares.index:
            p, c = pares.loc[r.id_registro], base.loc[pares.loc[r.id_registro, "id_camilo"]]
            fila = {"id_lina": r.id_registro, "id_camilo": c["id_registro"], "fuentes": f"{r.fuente};{c['fuente']}",
                    "doi": r.doi or c["doi"], "titulo": r.titulo, "anio": c["anio"]}
            if not p["en_periodo_final"]:
                fila.update(decision="excluir", criterio=FUERA, como_se_decidio=FUERA, nota="")
            elif not p["coinciden"]:
                s = res.loc[r.id_registro]
                fila.update(decision=s["decision_resuelta"], criterio=s["criterio_resuelto"],
                            como_se_decidio="resolucion_desacuerdo", nota=s["razon"])
            elif p["pasa_lina"]:
                fila.update(decision="incluir", criterio="", como_se_decidio="acuerdo", nota=r.nota)
            else:
                fila.update(decision="excluir", criterio=c["criterio"], como_se_decidio="acuerdo", nota=c["nota"])
        else:
            fila = {"id_lina": r.id_registro, "id_camilo": "", "fuentes": r.fuente, "doi": r.doi, "titulo": r.titulo,
                    "anio": r.anio, "decision": r.decision, "criterio": r.criterio, "como_se_decidio": "solo_lina",
                    "nota": r.nota}
            if not en_periodo(r.anio):
                fila.update(decision="excluir", criterio=FUERA, como_se_decidio=FUERA, nota="")
        filas.append(fila)

    for c in base[~base["id_registro"].isin(comun["id_camilo"])].itertuples():
        pasa = c.decision in ("incluir", "dudoso")
        fila = {"id_lina": "", "id_camilo": c.id_registro, "fuentes": c.fuente, "doi": c.doi, "titulo": c.titulo,
                "anio": c.anio, "decision": "incluir" if pasa else "excluir", "criterio": "" if pasa else c.criterio,
                "como_se_decidio": "solo_camilo", "nota": c.nota}
        if not en_periodo(c.anio):
            fila.update(decision="excluir", criterio=FUERA, como_se_decidio=FUERA, nota="")
        filas.append(fila)
    return pd.DataFrame(filas), comun


def tipo_de_documento(t: pd.DataFrame, scopus: pd.DataFrame) -> pd.Series:
    """Clasifica cada estudio en congreso, preprint u otro; si Scopus lo tiene, manda Scopus."""
    tipos = {normalizar_titulo(k): v[0] for k, v in _metadatos().items()}
    tipos.update(dict(zip(scopus["Title"].map(normalizar_titulo), scopus["Document Type"])))

    def grupo(fila) -> str:
        tipo = tipos.get(normalizar_titulo(fila["titulo"]), "")
        if tipo:
            return "congreso" if ("onference" in tipo or "Proceedings" in tipo) else "otro"
        return "preprint" if fila["fuentes"] == "arXiv" else "otro"

    return t.apply(grupo, axis=1)


def conteos(t: pd.DataFrame, comun: pd.DataFrame, lina: pd.DataFrame, camilo: pd.DataFrame, identificados: dict) -> dict:
    """Calcula las cifras para el diagrama PRISMA y el resultado del filtro en cada tamizaje."""
    base = camilo[camilo["criterio"] != "E6"]
    l_dentro, c_dentro = lina[lina["anio"].map(en_periodo)], base[base["anio"].map(en_periodo)]
    evaluados = t[t["criterio"] != FUERA]
    incluidos = t[t["decision"] == "incluir"]
    no = comun[~comun["coinciden"]]
    return {
        "periodo": {"desde": DESDE, "hasta": HASTA},
        "identificados": {**identificados, "total": sum(identificados.values())},
        "duplicados": {"dentro_de_lina": sum(v for k, v in identificados.items() if k in ("wos", "ieee")) - len(lina),
                       "dentro_de_camilo": len(camilo) - len(base), "entre_lina_y_camilo": len(comun)},
        "unicos": len(t),
        "fuera_de_periodo": int((t["criterio"] == FUERA).sum()),
        "evaluados_en_periodo": len(evaluados),
        "excluidos_por_criterio": evaluados.loc[evaluados["decision"] == "excluir", "criterio"].value_counts().sort_index().to_dict(),
        "incluidos": len(incluidos),
        "incluidos_por_tipo": incluidos["tipo"].value_counts().to_dict(),
        "como_se_decidio_los_incluidos": incluidos["como_se_decidio"].value_counts().to_dict(),
        "por_tamizaje_en_periodo": {
            "lina": {"evaluados": len(l_dentro), "incluir": int((l_dentro["decision"] == "incluir").sum()),
                     "excluir": int((l_dentro["decision"] == "excluir").sum()), "fuera_de_periodo": len(lina) - len(l_dentro)},
            "camilo": {"evaluados": len(c_dentro), "pasan": int(c_dentro["decision"].isin(["incluir", "dudoso"]).sum()),
                       "excluir": int((c_dentro["decision"] == "excluir").sum()), "fuera_de_periodo": len(base) - len(c_dentro)},
        },
        "acuerdo_en_periodo": acuerdo(comun[comun["en_periodo_final"]]),
        "desacuerdos": {"total": len(no), "fuera_de_periodo": int((~no["en_periodo_final"]).sum()),
                        "resueltos": int(no["en_periodo_final"].sum()),
                        **{d: int((t.loc[t["como_se_decidio"] == "resolucion_desacuerdo", "decision"] == d).sum())
                           for d in ("incluir", "excluir")}},
    }


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--camilo", required=True)
    args.add_argument("--scopus", required=True)
    a = args.parse_args()

    leer = lambda ruta: pd.read_csv(ruta, dtype=str, keep_default_na=False)
    lina, camilo, scopus = leer(CARPETA / "tamizaje_lina.csv"), leer(a.camilo), leer(a.scopus)
    t, comun = consolidar(lina, camilo, leer(CARPETA / "resolucion_desacuerdos.csv"))
    t["tipo"] = tipo_de_documento(t, scopus)
    t.sort_values(["decision", "id_camilo", "id_lina"]).to_csv(CARPETA / "tamizaje_conjunto.csv", index=False, encoding="utf-8")

    previos = json.loads((CARPETA / "tamizaje_lina_conteos.json").read_text(encoding="utf-8"))["identificados"]
    fuentes = camilo["fuente"].value_counts()
    identificados = {"scopus": int(fuentes["Scopus"]), "arxiv": int(fuentes["arXiv"]),
                     "wos": previos["W1_wos"], "ieee": previos["I1_ieee"]}
    resumen = conteos(t, comun, lina, camilo, identificados)
    (CARPETA / "tamizaje_conjunto_conteos.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
