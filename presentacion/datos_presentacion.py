"""Reúne las cifras de la presentación desde los archivos de resultados. No escribe ninguna a mano.

Uso:
    python presentacion/datos_presentacion.py [--definitiva CARPETA]   # escribe presentacion/datos.json

Cada archivo se busca primero en el árbol de trabajo y después en las ramas de `REFS`, en ese orden, así
que funciona antes y después de fusionar los PR. Si un archivo no está en ninguna parte, su cifra queda
en null y la diapositiva dice «pendiente». Junto a cada bloque va la ruta y la rama de donde salió.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
REFS = ["origin/main", "origin/camilo/modelo-original", "origin/camilo/artefactos-todos",
        "origin/camilo/incertidumbre-e3", "origin/lina/semillas-e3", "origin/camilo/estadistica-e3"]


def leer(ruta: str) -> tuple[str | None, str | None]:
    """Contenido del archivo y de dónde salió (árbol de trabajo o rama)."""
    p = RAIZ / ruta
    if p.exists():
        return p.read_text(encoding="utf-8"), "árbol de trabajo"
    for ref in REFS:
        r = subprocess.run(["git", "-C", str(RAIZ), "show", f"{ref}:{ruta}"], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout, ref
    return None, None


def csv(ruta: str) -> tuple[pd.DataFrame | None, str | None]:
    texto, origen = leer(ruta)
    return (pd.read_csv(io.StringIO(texto), dtype={"cod_mpio": str}), origen) if texto is not None else (None, None)


def js(ruta: str) -> tuple[dict | None, str | None]:
    texto, origen = leer(ruta)
    return (json.loads(texto), origen) if texto is not None else (None, None)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--definitiva", type=Path, help="carpeta de salida de la definitiva del original")
    args = a.parse_args()
    d: dict = {"fuentes": {}}

    def fuente(clave, ruta, origen):
        d["fuentes"][clave] = f"{ruta} ({origen})" if origen else f"{ruta} (pendiente)"

    desc, o = js("eda/resultados/problema_descripcion.json"); fuente("descripcion", "eda/resultados/problema_descripcion.json", o)
    gen, o2 = js("eda/resultados/general_resultados.json"); fuente("general", "eda/resultados/general_resultados.json", o2)
    d["panel"] = {k: desc[k] for k in ("filas", "corredores", "mercados", "municipios_origen", "semanas_objetivo",
                                       "primera_semana_objetivo", "ultima_semana_objetivo")} if desc else None
    if gen:
        d["panel"]["prevalencia"] = gen["objetivo"]["prevalencia_interrupcion"]
        d["anual"] = [{"anio": r["anio_t1"], "interrupcion": r["interrupcion"]} for r in gen["temporal"]["anual"]]
        d["particion"] = gen["particion"]["tabla"]
    ser, o = js("eda/resultados/series_resultados.json"); fuente("series", "eda/resultados/series_resultados.json", o)
    if ser:
        d["acf1"] = ser["dependencia"]["acf_nacional"][1]
        d["fuerza_estacional"] = ser["descomposicion"]["fuerza_estacionalidad"]

    lim, o = js("resultados/piloto_limitacion_e2.json"); fuente("limitacion", "resultados/piloto_limitacion_e2.json", o)
    d["limitacion"] = {m: {"razon": lim[m]["razon"], "ic95": lim[m]["ic95"], "mae_interrupcion": lim[m]["mae_interrupcion"],
                           "mae_resto": lim[m]["mae_resto"]} for m in ("tft", "patchtst", "nbeats")} if lim else None

    e3, oe3 = csv("estadistica/resultados_e3/metricas_por_corrida.csv")
    ref10, _ = csv("resultados/semillas_e3/comparacion_10/tabla_por_modelo.csv")
    if e3 is not None:
        auc = "auc_interrupcion" if "auc_interrupcion" in e3 else "auc"
        b = e3.groupby("modelo").agg(semillas=("semilla", "nunique"), mae_media=("mae", "mean"), mae_de=("mae", "std"),
                                     auc=(auc, "mean")).reset_index()
        if ref10 is not None:
            b = pd.concat([b, ref10[ref10["semillas"] == 1][["modelo", "semillas", "mae_media", "mae_de", "auc"]]])
        d["benchmark"] = b.to_dict("records")
        fuente("benchmark", "estadistica/resultados_e3/metricas_por_corrida.csv", oe3)
        g, _ = js("estadistica/resultados_e3/global.json")
        if g:
            d["mcs"] = {"conjunto": g["mcs"]["conjunto"], "alfa": g["mcs"]["alfa"]}
        fam, _ = csv("estadistica/resultados_e3/familia_principal.csv")
        if fam is not None:
            redes = fam[fam["rival"] != "lineal"]
            menor = redes[redes["dif_media_semillas"] < 0]
            d["r3_detalle"] = {"redes": int(len(redes)), "menor": int(len(menor)),
                               "significativas": int((menor["p_max_holm"] < 0.05).sum()),
                               "equivalentes": int(redes["equivalente_tost"].sum()),
                               "dif_tft": float(fam.loc[fam["rival"] == "tft", "dif_media_semillas"].iloc[0]),
                               "p_tft": float(fam.loc[fam["rival"] == "tft", "p_max_holm"].iloc[0])}
    for ruta in ([] if e3 is not None else ["estadistica/resultados_e3/tabla_por_modelo.csv", "resultados/semillas_e3/comparacion_10/tabla_por_modelo.csv",
                 "estadistica/resultados_e2/tabla_por_modelo.csv"]):
        t, o = csv(ruta)
        if t is not None:
            fuente("benchmark", ruta, o)
            d["benchmark"] = t[["modelo", "semillas", "mae_media", "mae_de", "auc"]].to_dict("records")
            g, og = js(ruta.replace("tabla_por_modelo.csv", "global.json"))
            if g:
                d["mcs"] = {"conjunto": g["mcs"]["conjunto"], "alfa": g["mcs"]["alfa"]}
            break

    k, o = csv("resultados/costo_inferencia.csv"); fuente("costo", "resultados/costo_inferencia.csv", o)
    d["costo"] = k[["modelo", "parametros", "mflops_por_observacion", "ms_lote_1_mediana", "memoria_pico_mb_lote_512",
                    "mae_2025_exportado"]].to_dict("records") if k is not None else None

    dev, o = csv("resultados/original_desarrollo.csv"); fuente("desarrollo", "resultados/original_desarrollo.csv", o)
    if dev is not None:
        d["desarrollo"] = dev.pivot_table(index="variante", columns="pliegue", values="mae").round(5).to_dict("index")
        piv = dev.pivot_table(index=["pliegue", "semilla"], columns="variante", values="mae")
        d["desarrollo_dif"] = {ab: float((piv["original"] - piv[ab]).mean()) for ab in ("fija", "sin_regimen")}
    tasa, o = csv("resultados/original_tasa.csv"); fuente("tasa", "resultados/original_tasa.csv", o)
    d["tasa"] = tasa[["tasa_aprendizaje", "mae_parada", "mejor_epoca"]].to_dict("records") if tasa is not None else None

    pot, o = js("experiments/potencia_e3.json"); fuente("potencia", "experiments/potencia_e3.json", o)
    if pot:
        c = pot["casos"]["mediana_e2"]
        d["potencia"] = {"m": pot["m"], "delta": pot["delta"], "alfa_ajustado": pot["alfa_ajustado"],
                         "mde_con_10": c["mde_con_10"], "potencia_conjunta_con_12": c["potencia_conjunta_con_12"]}

    conf, o = csv("estadistica/resultados_e3_incertidumbre/conformal_resumen.csv")
    fuente("conformal", "estadistica/resultados_e3_incertidumbre/conformal_resumen.csv", o)
    if conf is not None:
        p = conf[conf["variante"] == "adaptativa"]
        d["conformal"] = {"cobertura_min": float(p["cobertura_total"].min()), "cobertura_max": float(p["cobertura_total"].max()),
                          "interrupcion_min": float(p["cobertura_interrupcion"].min()),
                          "interrupcion_max": float(p["cobertura_interrupcion"].max()),
                          "ancho_medio": float(p["ancho_total"].mean())}

    r3, o = js("estadistica/resultados_e3/global.json"); fuente("r3", "estadistica/resultados_e3/global.json", o)
    d["r3"] = r3["veredicto"] if r3 else None

    if args.definitiva and (args.definitiva / "resultados" / "metricas_por_corrida.csv").exists():
        m = pd.read_csv(args.definitiva / "resultados" / "metricas_por_corrida.csv")
        d["original_2025"] = {"semillas": int(len(m)), "mae_media": float(m["mae"].mean()), "mae_de": float(m["mae"].std(ddof=1)),
                              "auc_media": float(m["auc"].mean())}
        fuente("original_2025", str(args.definitiva / "resultados/metricas_por_corrida.csv"), "carpeta local")

    il, o = csv("resultados/conjuntos_adicionales/ilinet/metricas_por_corrida.csv")
    fuente("ilinet", "resultados/conjuntos_adicionales/ilinet/metricas_por_corrida.csv", o)
    d["ilinet"] = il.groupby("modelo")["mae"].agg(["mean", "count"]).round(5).reset_index().to_dict("records") if il is not None else None

    ad, o = js("resultados/conjuntos_adicionales/analisis_e3/resumen.json")
    fuente("adicionales", "resultados/conjuntos_adicionales/analisis_e3/resumen.json", o)
    pares, _ = csv("resultados/conjuntos_adicionales/analisis_e3/consistencia_por_conjunto.csv")
    if ad is not None and pares is not None:
        peores = pares[pares["original_peor"]]
        ad["peores"] = peores[["conjunto", "rival", "dif_media", "p_t_holm"]].to_dict("records")
    d["adicionales"] = ad

    salida = RAIZ / "presentacion" / "datos.json"
    import math

    def limpio(x):   # JSON válido: NaN e infinitos pasan a null
        if isinstance(x, dict):
            return {k: limpio(v) for k, v in x.items()}
        if isinstance(x, list):
            return [limpio(v) for v in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x
    salida.write_text(json.dumps(limpio(d), ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    for clave, f in d["fuentes"].items():
        print(f"{clave:12s} {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
