"""Compara expresión por expresión el detector de familias de Camilo con el de Lina.

Uso (desde literatura/):
    python3 scripts_camilo/comparar_detectores.py

Aplica los dos detectores al título, el resumen y las palabras clave de los 480 estudios incluidos en
`tamizaje_camilo.csv` (Scopus y arXiv), y los dos al mismo texto, para aislar la diferencia que viene
de las expresiones regulares. El de Camilo es `FAM` de `extraer_texto_completo.py`. El de Lina es
`FAMILIAS` de `contar_modelos_conjunto.py` en la rama `origin/lina/pipeline`, leído con `git show`
para no copiarlo a mano. Escribe `comparacion_detectores.json` y `comparacion_detectores.csv`.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd

LIT = Path(__file__).resolve().parents[1]
RAMA_LINA = "origin/lina/pipeline"


def diccionario_de(codigo: str, nombre: str) -> dict[str, str]:
    """Evalúa la asignación `nombre = {...}` de un archivo fuente sin ejecutar el resto."""
    for nodo in ast.parse(codigo).body:
        if isinstance(nodo, ast.Assign) and any(getattr(t, "id", None) == nombre for t in nodo.targets):
            return ast.literal_eval(nodo.value)
    raise KeyError(nombre)


def detectores() -> tuple[dict[str, str], dict[str, str], str]:
    propio = diccionario_de((LIT / "scripts_camilo" / "extraer_texto_completo.py").read_text(), "FAM")
    commit = subprocess.check_output(["git", "rev-parse", "--short", RAMA_LINA], cwd=LIT, text=True).strip()
    fuente = subprocess.check_output(["git", "show", f"{RAMA_LINA}:literatura/contar_modelos_conjunto.py"],
                                     cwd=LIT, text=True)
    return propio, diccionario_de(fuente, "FAMILIAS"), commit


def textos() -> dict[str, str]:
    """id_registro -> título, resumen y palabras clave de los estudios incluidos."""
    t = pd.read_csv(LIT / "tamizaje_camilo.csv")
    incl = t[t["decision"] != "excluir"]
    s = pd.read_csv(LIT / "registros" / "scopus_2026-11-07_S1.csv", dtype=str, keep_default_na=False)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    arx = ET.parse(LIT / "registros" / "arxiv_2026-11-07_A1.xml").getroot().findall("a:entry", ns)
    salida = {}
    for r in incl.itertuples():
        fuente, num = r.id_registro.split("-")
        if fuente == "S1":
            f = s.iloc[int(num) - 1]
            assert f["Title"] == r.titulo, r.id_registro
            salida[r.id_registro] = " ".join([f["Title"], f["Abstract"], f["Author Keywords"], f["Index Keywords"]])
        else:
            e = arx[int(num) - 1]
            salida[r.id_registro] = " ".join(x.text or "" for x in (e.find("a:title", ns), e.find("a:summary", ns)))
    return salida


def familias(texto: str, patrones: dict[str, str]) -> set[str]:
    t = texto.lower()
    return {k for k, p in patrones.items() if re.search(p, t)}


def main() -> None:
    propio, lina, commit = detectores()
    tx = textos()
    filas, pares = [], Counter()
    for i, texto in tx.items():
        a, b = familias(texto, propio), familias(texto, lina)
        filas.append({"id_registro": i, "solo_camilo": ";".join(sorted(a - b)), "solo_lina": ";".join(sorted(b - a)),
                      "nivel_camilo": "A" if len(a) >= 2 else "B" if a else "C",
                      "nivel_lina": "A" if len(b) >= 2 else "B" if b else "C"})
        for f in a - b:
            pares[(f, "solo_camilo")] += 1
        for f in b - a:
            pares[(f, "solo_lina")] += 1
    d = pd.DataFrame(filas)
    comunes = set(propio) & set(lina)
    conteo = {f: {"camilo": sum(f in familias(x, propio) for x in tx.values()),
                  "lina": sum(f in familias(x, lina) for x in tx.values())} for f in sorted(set(propio) | set(lina))}
    top3 = {q: [f for f, _ in sorted(((f, c[q]) for f, c in conteo.items()), key=lambda z: -z[1])[:3]]
            for q in ("camilo", "lina")}
    res = {
        "fecha": "2026-11-09",
        "commit_lina": commit,
        "estudios": len(tx),
        "familias_solo_en_un_detector": {"camilo": sorted(set(propio) - set(lina)), "lina": sorted(set(lina) - set(propio))},
        "estudios_con_alguna_diferencia": int(((d["solo_camilo"] != "") | (d["solo_lina"] != "")).sum()),
        "estudios_con_diferencia_en_familias_comunes": int(sum(
            bool((set(r.solo_camilo.split(";")) | set(r.solo_lina.split(";"))) & comunes) for r in d.itertuples())),
        "nivel_igual": round(float((d["nivel_camilo"] == d["nivel_lina"]).mean()), 4),
        "diferencias_por_familia": {f"{f}|{lado}": n for (f, lado), n in pares.most_common()},
        "conteo_por_familia": conteo,
        "tres_primeras": top3,
    }
    (LIT / "comparacion_detectores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    d.to_csv(LIT / "comparacion_detectores.csv", index=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
