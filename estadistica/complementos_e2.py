"""Complementos del Entregable 2 que faltaban frente al enunciado. Ninguno cambia las decisiones
confirmatorias del preregistro v2.

1. Tabla B (sección 7.2, condición ii): brecha entre entrenamiento y validación con el margen
   preregistrado δg = 0,032 (preregistro v2, sección 2), Wilcoxon unilateral sobre las 8 semillas
   (Holm entre modelos solo como dato). La pérdida de entrenamiento es la media de la época con
   abandono activo, como la registra el entrenamiento. Además, validación frente a prueba
   (condición iv) y sensibilidad a la semilla.
2. Sección 14.6: modelo de efectos principales e interacciones sobre la fase 1 de la búsqueda del MLP,
   tendencia sobre log2 del ancho, con y sin abandono pareado por anchos, dispersión entre
   arquitecturas frente a la de semillas, brecha por ancho total y patrón, y frontera de Pareto.
3. Sección 13.2: modelo de efectos mixtos sobre el MAE semanal de 2025 (efecto fijo del modelo,
   efecto aleatorio de la semana y de la semilla anidada en el modelo) y descomposición de la varianza.
   Es descriptivo: no corrige la autocorrelación entre semanas, así que sus IC son más estrechos que
   los de Diebold–Mariano.
4. Apéndice B: reproducción independiente de la tabla principal desde las predicciones, sin usar
   `comparacion.py`, con la discrepancia máxima.

Uso:
    python estadistica/complementos_e2.py --predicciones <resultados/predicciones/prueba> \
        --corridas <resultados/corridas> <definitiva_e2_a/resultados/corridas> <definitiva_e2_b/resultados/corridas>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import comparacion as K  # noqa: E402

DELTA_G = 0.032       # preregistro v2, sección 2
ALFA = 0.05
REDES = ["mlp", "cnn", "lstm", "mlp_e2", "patchtst", "tft", "itransformer", "dlinear", "nbeats", "nhits",
         "transformer", "tcn", "gru", "rnn"]
CON_SEMILLAS = REDES + ["lineal"]
PATRON = re.compile(r"^(?P<modelo>[a-z0-9_]+?)_p0_s(?P<semilla>\d+)$")


# ---------------------------------------------------------------------------------------------
# 1. Tabla B

def leer_corridas(carpetas: list[Path]) -> pd.DataFrame:
    """Una fila por corrida definitiva (pliegue 0): pérdidas de la etapa 1 en su mejor época."""
    filas = []
    for c in carpetas:
        for j in sorted(Path(c).glob("*_p0_s*.json")):
            m = PATRON.match(j.stem)
            if not m or m["modelo"] not in CON_SEMILLAS:
                continue
            curvas = j.with_name(j.stem + "_curvas_etapa_1.csv")
            if not curvas.exists():
                continue
            info = json.loads(j.read_text(encoding="utf-8"))
            e1 = info.get("etapa_1") or {}
            mejor = int(e1.get("mejor_epoca", info.get("mejor_epoca")))
            cv = pd.read_csv(curvas)
            fila = cv[cv.epoca == mejor]
            if fila.empty:
                raise ValueError(f"{curvas.name}: no está la época {mejor}")
            r = fila.iloc[0]
            filas.append({"modelo": m["modelo"], "semilla": int(m["semilla"]), "mejor_epoca": mejor,
                          "epocas_etapa_1": int(cv.epoca.max()), "mae_entrenamiento": float(r.perdida_entrenamiento),
                          "mae_validacion": float(r.perdida_validacion)})
    d = pd.DataFrame(filas).drop_duplicates(["modelo", "semilla"]).sort_values(["modelo", "semilla"])
    d["brecha"] = d.mae_validacion - d.mae_entrenamiento
    return d.reset_index(drop=True)


def registro_corridas(carpetas: list[Path]) -> pd.DataFrame:
    """Registro por corrida definitiva para las fichas de modelo: sesiones (reinicios), épocas y entorno."""
    filas = []
    for c in carpetas:
        for j in sorted(Path(c).glob("*_p0_s*.json")):
            m = PATRON.match(j.stem)
            if not m or m["modelo"] not in CON_SEMILLAS:
                continue
            i = json.loads(j.read_text(encoding="utf-8"))
            e1 = i.get("etapa_1") or {}
            ses = i.get("sesiones") or []
            cfg = e1.get("config") or i.get("config") or {}
            filas.append({"modelo": m["modelo"], "semilla": int(m["semilla"]), "sesiones": len(ses),
                          "epocas_etapa_1": e1.get("epocas"), "mejor_epoca": e1.get("mejor_epoca", i.get("mejor_epoca")),
                          "epocas_etapa_2": i.get("epocas"), "tasa_aprendizaje": cfg.get("tasa_aprendizaje"),
                          "segundos_etapa_1": e1.get("segundos_entrenamiento"),
                          "segundos_etapa_2": i.get("segundos_entrenamiento"),
                          "commit": (ses[-1] if ses else {}).get("commit"),
                          "gpu": (ses[-1] if ses else {}).get("gpu")})
    return pd.DataFrame(filas).drop_duplicates(["modelo", "semilla"]).sort_values(["modelo", "semilla"])


def brecha_sobreajuste(c: pd.DataFrame, delta_g: float = DELTA_G) -> pd.DataFrame:
    """H0: brecha mediana ≥ δg; H1: brecha < δg (Wilcoxon unilateral sobre brecha − δg), Holm entre modelos."""
    filas = []
    for m, g in c.groupby("modelo"):
        x = g.brecha.to_numpy() - delta_g
        w = stats.wilcoxon(x, alternative="less") if len(x) >= 2 else None
        filas.append({"modelo": m, "semillas": len(x), "brecha_mediana": float(np.median(g.brecha)),
                      "brecha_media": float(g.brecha.mean()), "brecha_max": float(g.brecha.max()),
                      "p_wilcoxon": float(w.pvalue) if w else np.nan})
    t = pd.DataFrame(filas)
    # Decisión preregistrada: Wilcoxon unilateral por modelo con α = 0,05. Holm solo se informa: con 8
    # semillas el p exacto mínimo es 1/256 = 0,0039, mayor que el primer umbral de Holm con 15 modelos.
    t["p_holm"] = K.holm(t.p_wilcoxon.to_numpy())["p_holm"].to_numpy()
    t["cumple"] = t.p_wilcoxon < ALFA
    return t.sort_values("brecha_mediana")


def validacion_frente_prueba(c: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    """Diferencia validación (bloque de parada) − prueba (2025) por semilla, con t pareada y Wilcoxon."""
    x = c.merge(met[["modelo", "semilla", "mae"]], on=["modelo", "semilla"])
    filas = []
    for m, g in x.groupby("modelo"):
        d = (g.mae_validacion - g.mae).to_numpy()
        lo, hi = K.ic_t(d)
        filas.append({"modelo": m, "semillas": len(d), "mae_validacion": float(g.mae_validacion.mean()),
                      "mae_prueba": float(g.mae.mean()), "diferencia": float(d.mean()), "ic_inf": lo, "ic_sup": hi,
                      "p_t": float(stats.ttest_1samp(d, 0).pvalue), "p_wilcoxon": float(stats.wilcoxon(d).pvalue)})
    return pd.DataFrame(filas).sort_values("diferencia")


def sensibilidad_semilla(df: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    """Coeficiente de variación entre semillas y Friedman de las semillas con las semanas como bloques."""
    sem = K.perdida_semanal(df, "abs")
    filas = []
    for m in sorted(set(met.modelo) & set(CON_SEMILLAS)):
        mae = met.loc[met.modelo == m, "mae"]
        if mae.size < 2:
            continue
        t = sem[m].dropna()
        f = stats.friedmanchisquare(*[t[c].to_numpy() for c in t.columns])
        filas.append({"modelo": m, "semillas": int(mae.size), "cv_mae": float(mae.std(ddof=1) / mae.mean()),
                      "de_mae": float(mae.std(ddof=1)), "friedman_chi2": float(f.statistic), "p_friedman": float(f.pvalue)})
    t = pd.DataFrame(filas)
    t["p_holm"] = K.holm(t.p_friedman.to_numpy())["p_holm"].to_numpy()
    return t.sort_values("cv_mae")


# ---------------------------------------------------------------------------------------------
# 2. Sección 14.6: espacio de arquitecturas del MLP

def efectos_busqueda(f1: pd.DataFrame, f2: pd.DataFrame) -> dict:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    d = f1.copy()
    for i in (1, 2, 3):
        d[f"W{i}"] = d[f"w{i}"].astype(str)
    mod = smf.ols("mae_parada ~ C(W1) + C(W2) + C(W3) + b1 + b2 + b3 + b1:b2 + b1:b3 + b2:b3", data=d).fit()
    a = anova_lm(mod, typ=2)
    ss_tot = float(((d.mae_parada - d.mae_parada.mean()) ** 2).sum())
    a["eta2"] = a["sum_sq"] / ss_tot
    factores = a.drop(index="Residual")
    factores["p_holm"] = K.holm(factores["PR(>F)"].to_numpy())["p_holm"].to_numpy()
    anova = factores.rename(columns={"PR(>F)": "p"}).reset_index(names="factor")
    anova["factor"] = anova.factor.str.replace(r"C\(W(\d)\)", r"ancho capa \1", regex=True)

    # Tendencia sobre log2 del ancho, una por capa, con los demás factores constantes
    tend = smf.ols("mae_parada ~ np.log2(w1) + np.log2(w2) + np.log2(w3) + b1 + b2 + b3", data=d).fit()
    ci = tend.conf_int()
    tendencia = pd.DataFrame({"capa": [1, 2, 3],
                              "pendiente_log2": [tend.params[f"np.log2(w{i})"] for i in (1, 2, 3)],
                              "ic_inf": [ci.loc[f"np.log2(w{i})", 0] for i in (1, 2, 3)],
                              "ic_sup": [ci.loc[f"np.log2(w{i})", 1] for i in (1, 2, 3)],
                              "p": [tend.pvalues[f"np.log2(w{i})"] for i in (1, 2, 3)]})

    # Coeficientes del abandono con IC (tamaño de efecto en unidades de MAE)
    ci_m = mod.conf_int()
    abandono = pd.DataFrame([{"termino": k, "efecto": mod.params[k], "ic_inf": ci_m.loc[k, 0], "ic_sup": ci_m.loc[k, 1],
                              "p": mod.pvalues[k]} for k in ["b1", "b2", "b3", "b1:b2", "b1:b3", "b2:b3"]])

    # Sin abandono frente a con abandono, pareado por las 125 combinaciones de anchos
    d["anchos"] = d.w1.astype(str) + "-" + d.w2.astype(str) + "-" + d.w3.astype(str)
    d["con_abandono"] = (d.b1 + d.b2 + d.b3) > 0
    p = d.groupby(["anchos", "con_abandono"]).mae_parada.mean().unstack()
    dif = (p[True] - p[False]).to_numpy()
    w = stats.wilcoxon(dif)
    pareado = {"pares": int(dif.size), "diferencia_mediana": float(np.median(dif)), "p_wilcoxon": float(w.pvalue),
               "rango_biserial": float(K.rango_biserial_pareado(dif)), "frac_con_abandono_mejor": float((dif < 0).mean())}

    # Interacción ancho × abandono: ¿compensa el abandono en anchos altos?
    d["log2_total"] = np.log2(d.w1 + d.w2 + d.w3)
    inter = smf.ols("mae_parada ~ log2_total * con_abandono", data=d).fit()
    k = "log2_total:con_abandono[T.True]"
    interaccion = {"efecto": float(inter.params[k]), "ic_inf": float(inter.conf_int().loc[k, 0]),
                   "ic_sup": float(inter.conf_int().loc[k, 1]), "p": float(inter.pvalues[k])}

    # Dispersión entre arquitecturas frente a semillas (fase 2)
    de_semillas = float(f2.groupby("arquitectura").mae_parada.std(ddof=1).mean())
    dispersion = {"de_entre_arquitecturas_fase1": float(d.mae_parada.std(ddof=1)),
                  "rango_fase1": float(d.mae_parada.max() - d.mae_parada.min()),
                  "de_entre_semillas_fase2": de_semillas,
                  "razon": float(d.mae_parada.std(ddof=1) / de_semillas)}

    # Brecha entrenamiento-validación por ancho total y patrón de abandono
    d["brecha"] = d.mae_parada - d.perdida_entrenamiento
    d["patron"] = "b" + d.b1.astype(str) + d.b2.astype(str) + d.b3.astype(str)
    d["tercil_ancho"] = pd.qcut(d.log2_total, 3, labels=["bajo", "medio", "alto"])
    brecha = (d.pivot_table(index="patron", columns="tercil_ancho", values="brecha", aggfunc="mean", observed=False)
              .reset_index())

    # Frontera de Pareto: MAE de parada frente a parámetros y a segundos
    def no_dominadas(costo: str) -> list[str]:
        o = d.sort_values([costo, "mae_parada"])
        mejor, keep = np.inf, []
        for _, r in o.iterrows():
            if r.mae_parada < mejor:
                keep.append(r.arquitectura)
                mejor = r.mae_parada
        return keep
    pareto = {"parametros": no_dominadas("parametros"), "segundos": no_dominadas("segundos")}

    return {"anova": anova, "tendencia": tendencia, "abandono": abandono, "pareado": pareado,
            "interaccion": interaccion, "dispersion": dispersion, "brecha": brecha, "pareto": pareto,
            "r2": float(mod.rsquared), "n": int(len(d))}


def brecha_ganadora(f2: pd.DataFrame, ganadora: str, delta_g: float = DELTA_G) -> dict:
    g = f2[f2.arquitectura == ganadora]
    b = (g.mae_parada - g.perdida_entrenamiento).to_numpy()
    w = stats.wilcoxon(b - delta_g, alternative="less")
    return {"arquitectura": ganadora, "semillas": int(b.size), "brecha_mediana": float(np.median(b)),
            "p_wilcoxon": float(w.pvalue), "cumple": bool(w.pvalue < ALFA)}


# ---------------------------------------------------------------------------------------------
# 3. Sección 13.2: efectos mixtos y descomposición de la varianza

def efectos_mixtos(df: pd.DataFrame, modelos: list[str], referencia: str = "cnn") -> dict:
    import statsmodels.formula.api as smf

    sem = K.perdida_semanal(df[df.modelo.isin(modelos)], "abs").stack(["modelo", "semilla"], future_stack=True)
    d = sem.rename("y").reset_index().dropna()
    d["semana"] = d.semana_t1.astype(str)
    # La semilla va anidada en el modelo: la semilla 1 del TFT no es la misma unidad que la semilla 1 de la CNN.
    d["semilla"] = d.modelo + "_s" + d.semilla.astype(str)
    d["unico"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm(f"y ~ C(modelo, Treatment('{referencia}'))", d, groups="unico",
                          vc_formula={"semana": "0 + C(semana)", "semilla": "0 + C(semilla)"},
                          re_formula="0").fit(reml=True)
    vc = dict(zip(fit.model.exog_vc.names, np.asarray(fit.vcomp)))
    fijo = fit.fe_params
    pred_fijo = fit.model.exog @ fijo.to_numpy()
    comp = {"modelo": float(np.var(pred_fijo)), "semana": float(vc["semana"]), "semilla": float(vc["semilla"]),
            "residuo": float(fit.scale)}
    tot = sum(comp.values())
    var = pd.DataFrame({"componente": list(comp), "varianza": list(comp.values()),
                        "proporcion": [v / tot for v in comp.values()]})
    ci = fit.conf_int()
    filas = []
    for k in fijo.index:
        if not k.startswith("C(modelo"):
            continue
        m = re.search(r"\[T\.(.+)\]", k)[1]
        filas.append({"modelo": m, "diferencia": float(fijo[k]), "ic_inf": float(ci.loc[k, 0]),
                      "ic_sup": float(ci.loc[k, 1]), "p": float(fit.pvalues[k]),
                      "efecto_estandarizado": float(fijo[k] / np.sqrt(fit.scale))})
    con = pd.DataFrame(filas)
    con["p_holm"] = K.holm(con.p.to_numpy())["p_holm"].to_numpy()
    return {"varianza": var, "contrastes": con.sort_values("diferencia"), "referencia": referencia,
            "observaciones": int(len(d))}


# ---------------------------------------------------------------------------------------------
# 4. Reproducción independiente

def reproduccion_independiente(carpeta: Path, tabla: pd.DataFrame, met_ref: pd.DataFrame) -> dict:
    """Recalcula el MAE por corrida leyendo cada parquet con numpy, sin el código de `comparacion.py`."""
    filas = []
    for f in sorted(Path(carpeta).glob("*_s*.parquet")):
        m, s = f.stem.rsplit("_s", 1)
        x = pd.read_parquet(f, columns=["y_real", "y_pred"])
        filas.append({"modelo": m, "semilla": int(s),
                      "mae": float(np.mean(np.abs(x.y_real.to_numpy(np.float64) - x.y_pred.to_numpy(np.float64))))})
    r = pd.DataFrame(filas)
    por_corrida = r.merge(met_ref[["modelo", "semilla", "mae"]], on=["modelo", "semilla"], suffixes=("", "_ref"))
    medias = r.groupby("modelo").mae.mean().rename("mae").to_frame().join(tabla["mae_media"], how="inner")
    return {"corridas": int(len(por_corrida)), "modelos": int(len(medias)),
            "max_dif_corrida": float((por_corrida.mae - por_corrida.mae_ref).abs().max()),
            "max_dif_tabla": float((medias.mae - medias.mae_media).abs().max())}


# ---------------------------------------------------------------------------------------------

def ejecutar(predicciones: Path, corridas: list[Path], salida: Path) -> dict:
    salida.mkdir(parents=True, exist_ok=True)
    e2 = AQUI / "resultados_e2"
    met = pd.read_csv(e2 / "metricas_por_corrida.csv")
    tabla = pd.read_csv(e2 / "tabla_por_modelo.csv").set_index("modelo")

    registro_corridas(corridas).to_csv(salida / "registro_corridas.csv", index=False)
    c = leer_corridas(corridas)
    c.to_csv(salida / "brecha_por_corrida.csv", index=False)
    brecha_sobreajuste(c).to_csv(salida / "brecha_sobreajuste.csv", index=False)
    validacion_frente_prueba(c, met).to_csv(salida / "validacion_frente_prueba.csv", index=False)

    df = K.leer_predicciones(predicciones)
    sensibilidad_semilla(df, met).to_csv(salida / "sensibilidad_semilla.csv", index=False)

    f1 = pd.read_csv(RAIZ / "resultados" / "arquitectura_mlp_fase1.csv")
    f2 = pd.read_csv(RAIZ / "resultados" / "arquitectura_mlp_fase2.csv")
    gan = pd.read_csv(RAIZ / "resultados" / "arquitectura_mlp_elegida.csv").iloc[0]["ganadora"]
    ef = efectos_busqueda(f1, f2)
    for k in ("anova", "tendencia", "abandono", "brecha"):
        ef[k].to_csv(salida / f"busqueda_{k}.csv", index=False)
    resumen_busqueda = {k: ef[k] for k in ("pareado", "interaccion", "dispersion", "pareto", "r2", "n")}
    resumen_busqueda["brecha_ganadora"] = brecha_ganadora(f2, gan)
    (salida / "busqueda_resumen.json").write_text(json.dumps(resumen_busqueda, indent=1, ensure_ascii=False))

    mx = efectos_mixtos(df, REDES)
    mx["varianza"].to_csv(salida / "mixto_varianza.csv", index=False)
    mx["contrastes"].to_csv(salida / "mixto_contrastes.csv", index=False)

    rep = reproduccion_independiente(predicciones, tabla, met)
    rep["observaciones_mixto"] = mx["observaciones"]
    (salida / "reproduccion.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predicciones", type=Path, required=True)
    ap.add_argument("--corridas", type=Path, nargs="+", required=True)
    ap.add_argument("--salida", type=Path, default=AQUI / "resultados_e2_complementos")
    a = ap.parse_args()
    print(json.dumps(ejecutar(a.predicciones, a.corridas, a.salida), indent=1))


if __name__ == "__main__":
    main()
