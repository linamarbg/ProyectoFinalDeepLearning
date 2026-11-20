"""Análisis confirmatorio del Entregable 2, tal como lo fija preregistro/preregistro_e2.md (sección 7).

Uso:
    python estadistica/ejecutar_e2.py RUTA_PRUEBA [--salida estadistica/resultados_e2] [--sin-mase]

RUTA_PRUEBA es la carpeta de Drive `resultados/predicciones/prueba`, con las corridas de 2025 en el
formato <modelo>_s<semilla>.parquet: las del Entregable 1 (mlp, cnn, lstm, lineal y las referencias
con semilla 0) y las del Entregable 2 (mlp_e2 y los diez del Top 10).

Qué calcula:
    * métricas por corrida (MAE, RMSE, MASE, AUC de interrupción) y tabla por modelo;
    * F1: cada modelo del Top 10 frente a la CNN del Entregable 1; F2: frente a la mediana del
      entrenamiento. En cada contraste: Diebold–Mariano HLN (decisión) y Wilcoxon sobre las 52
      diferencias semanales, IC 95 % por bootstrap de bloques de 4 semanas (B = 10 000), Holm en la
      familia, dz y δ de Cliff, TOST y ROPE con ±δ, y Wilcoxon por semillas como sensibilidad;
    * global: Friedman con Iman–Davenport y Nemenyi (semillas como bloques) y Model Confidence Set
      (α = 0,10) sobre las pérdidas semanales;
    * adecuación: Mincer–Zarnowitz, Ljung–Box, ARCH-LM y BDS sobre la serie semanal de residuos.
      Con 52 semanas el BDS tiene un tamaño real muy por encima del nominal (rechaza incluso con
      ruido blanco), así que su p solo se informa como descriptivo.

Regla de decisión (preregistro): «supera» si p_Holm(DM) < 0,05 y la cota superior del IC de la
diferencia es menor que −δ; «equivalente» si p_Holm(DM) ≥ 0,05 y el TOST da equivalencia; si no,
«no concluyente». El p de DM es bilateral.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import ampliacion_e2 as A  # noqa: E402
import comparacion as K  # noqa: E402

DELTA = 0.0032
TOP10 = ["patchtst", "tft", "itransformer", "dlinear", "nbeats", "nhits", "transformer", "tcn", "gru", "rnn"]
BASELINE = "cnn"
MEDIANA = "mediana_entrenamiento"
REDES_E1 = ["mlp", "cnn", "lstm"]
EXTRA_E2 = ["mlp_e2"]
REFERENCIAS = ["mediana_entrenamiento", "ingenuo_estacional", "persistencia", "lineal"]
MIN_SEMILLAS = 6          # preregistro, sección 6: más de dos corridas perdidas saca al modelo
B_BOOT = 10_000
LARGO_BLOQUE = 4


def perdida_semanal_media(df: pd.DataFrame) -> pd.DataFrame:
    """Semanas × modelos: pérdida absoluta media de la semana, promediada sobre las semillas."""
    s = K.perdida_semanal(df, "abs")
    return s.T.groupby(level="modelo").mean().T


def contraste(lm: np.ndarray, lr: np.ndarray, seeds_m: pd.Series | None, seeds_r: pd.Series | None,
              delta: float) -> dict:
    """Un contraste modelo − referencia sobre las pérdidas semanales (negativo = el modelo es mejor)."""
    d = lm - lr
    dm = K.diebold_mariano_hln(lm, lr)
    w = stats.wilcoxon(d) if np.any(d != 0) else None
    ic = K.bootstrap_bloques(d, largo_bloque=LARGO_BLOQUE, B=B_BOOT)
    tost = K.tost_pareado(d, delta)
    rope = K.rope_bayesiano(d, delta)
    out = {"dif_media": float(d.mean()), "ic95_bloques": ic, "dm_hln": dm["dm_hln"], "p_dm": dm["p"],
           "p_wilcoxon_semanas": float(w.pvalue) if w else 1.0, "cohen_dz": K.cohen_dz(d),
           "cliff_delta": K.cliff_delta(lm, lr), "tost_p": tost["tost_p"], "equivalente_tost": tost["equivalente"],
           "rope_p_mejor": rope["p_izq"], "rope_p_equivalente": rope["p_rope"], "rope_p_peor": rope["p_der"]}
    if seeds_m is not None and seeds_r is not None:
        comunes = seeds_m.index.intersection(seeds_r.index)
        ds = (seeds_m[comunes] - seeds_r[comunes]).to_numpy()
        out["semillas_n"] = len(comunes)
        out["p_wilcoxon_semillas"] = float(stats.wilcoxon(ds).pvalue) if len(ds) > 1 and np.any(ds != 0) else np.nan
    return out


def decidir(fila: pd.Series, delta: float) -> str:
    if fila["p_holm_dm"] < 0.05 and fila["ic95_bloques"][1] < -delta:
        return "supera"
    if fila["p_holm_dm"] >= 0.05 and fila["equivalente_tost"]:
        return "equivalente"
    return "no concluyente"


def lectura_a3(fila: pd.Series, delta: float) -> str:
    """Categoría de la plantilla A.3 del enunciado. Es descriptiva: no cambia `decision`, que sigue la
    regla del preregistro. La regla preregistrada no tiene categoría para una diferencia significativa
    que cabe dentro de ±δ; aquí se nombra como «significativa sin relevancia»."""
    lo, hi = fila["ic95_bloques"]
    signo = "mejor" if fila["dif_media"] < 0 else "peor"
    if fila["p_holm_dm"] < 0.05:
        if hi < -delta or lo > delta:
            return f"significativa y relevante ({signo})"
        if fila["equivalente_tost"]:
            return f"significativa sin relevancia ({signo})"
        return f"significativa, relevancia no concluyente ({signo})"
    return "equivalente" if fila["equivalente_tost"] else "no concluyente"


def familia(semanal: pd.DataFrame, met: pd.DataFrame, modelos: list[str], ref: str, delta: float) -> pd.DataFrame:
    mae_sem = met.pivot(index="semilla", columns="modelo", values="mae")
    filas = []
    for m in modelos:
        sm = mae_sem[m].dropna() if m in mae_sem else None
        sr = mae_sem[ref].dropna() if ref in mae_sem and mae_sem[ref].notna().sum() > 1 else None
        filas.append({"modelo": m, "referencia": ref,
                      **contraste(semanal[m].to_numpy(), semanal[ref].to_numpy(), sm, sr, delta)})
    t = pd.DataFrame(filas)
    t["p_holm_dm"] = K.holm(t["p_dm"].to_numpy())["p_holm"].to_numpy()
    t["p_holm_wilcoxon_semanas"] = K.holm(t["p_wilcoxon_semanas"].to_numpy())["p_holm"].to_numpy()
    t["decision"] = t.apply(decidir, axis=1, delta=delta)
    t["lectura_a3"] = t.apply(lectura_a3, axis=1, delta=delta)
    return t


def escribir_resumen(salida: Path, resumen: pd.DataFrame, f1: pd.DataFrame, f2: pd.DataFrame, fr: dict,
                     mcs: dict, ade: pd.DataFrame, delta: float) -> None:
    """Resumen en Markdown con las cifras de los CSV (para el informe y el libro)."""
    def ic(x):
        return f"{x[0]:+.5f} a {x[1]:+.5f}"
    L = ["# Análisis confirmatorio del Entregable 2", "",
         f"Generado por `estadistica/ejecutar_e2.py`. δ = {delta}. Pérdida: MAE semanal (52 semanas de 2025),",
         "promediada sobre las semillas. Diferencia = modelo − referencia (negativa: el modelo es mejor).", "",
         "## Métricas por modelo", "", "| Modelo | Semillas | MAE (media ± DE) | RMSE | MASE | AUC interrupción |",
         "| --- | --- | --- | --- | --- | --- |"]
    for m, r in resumen.iterrows():
        de = "" if pd.isna(r["mae_de"]) else f" ± {r['mae_de']:.4f}"
        L.append(f"| {m} | {int(r['semillas'])} | {r['mae_media']:.4f}{de} | {r['rmse']:.4f} | "
                 f"{r['mase']:.4f} | {r['auc']:.4f} |")
    for titulo, t in (("F1: frente a la CNN del Entregable 1", f1), ("F2: frente a la mediana del entrenamiento", f2)):
        L += ["", f"## {titulo}", "", "| Modelo | Diferencia | IC 95 % (bloques) | p DM | p Holm | p Wilcoxon semanas | "
              "dz | Decisión (preregistro) | Lectura A.3 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in t.itertuples():
            L.append(f"| {r.modelo} | {r.dif_media:+.5f} | {ic(r.ic95_bloques)} | {r.p_dm:.2g} | {r.p_holm_dm:.2g} | "
                     f"{r.p_wilcoxon_semanas:.2g} | {r.cohen_dz:.2f} | {r.decision} | {r.lectura_a3} |")
    rangos = sorted(fr["rangos_medios"].items(), key=lambda x: x[1])
    L += ["", "## Global", "",
          f"- Friedman: χ² = {fr['chi2']:.2f}, p = {fr['p']:.2g}; Iman–Davenport F = {fr['iman_davenport']['F']:.2f}, "
          f"p = {fr['iman_davenport']['p_F']:.2g}; W de Kendall = {fr['kendall_W']:.2f}; "
          f"diferencia crítica de Nemenyi = {fr['diferencia_critica']:.2f} rangos.",
          "- Rangos medios: " + ", ".join(f"{k} {v:.2f}" for k, v in rangos) + ".",
          f"- Model Confidence Set (α = 0,10): {', '.join(mcs['conjunto'])}.", "",
          "## Adecuación (residuos semanales)", "",
          "| Modelo | MZ a | MZ b | p MZ | p Ljung–Box (4) | p ARCH-LM | p BDS (descriptivo) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in ade.itertuples():
        L.append(f"| {r.modelo} | {r.mz_a:.3f} | {r.mz_b:.3f} | {r.mz_p:.2g} | {r.ljung_box_p_4:.2f} | "
                 f"{r.arch_p:.2f} | {r.bds_p_dim2:.2f} |")
    (salida / "resumen.md").write_text("\n".join(L) + "\n")


def adecuacion(df: pd.DataFrame, modelos: list[str]) -> pd.DataFrame:
    """Residuos semanales del pronóstico promedio sobre semillas (y y ŷ medios por semana)."""
    filas = []
    for m in modelos:
        g = df[df["modelo"] == m].groupby("semana_t1")[["y_real", "y_pred"]].mean().sort_index()
        r = (g["y_real"] - g["y_pred"]).to_numpy()
        mz = A.mincer_zarnowitz(g["y_real"].to_numpy(), g["y_pred"].to_numpy())
        lb = K.ljung_box(r, rezagos=(4,))
        arch = A.arch_lm(r, rezagos=4)
        bds = K.bds_residuos(r, max_dim=2)
        filas.append({"modelo": m, "mz_a": mz["a"], "mz_b": mz["b"], "mz_p": mz["p"],
                      "ljung_box_p_4": float(lb["p"].iloc[0]), "arch_p": arch["p_LM"],
                      "bds_p_dim2": float(np.asarray(bds.iloc[0, -1]).ravel()[0]) if len(bds) else np.nan})
    return pd.DataFrame(filas)


def a_json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    if isinstance(x, (tuple, np.ndarray)):
        return list(x)
    raise TypeError(type(x))


def ejecutar(carpeta: Path, salida: Path, escala: float | None, delta: float = DELTA) -> dict:
    df = K.leer_predicciones(carpeta)
    met = K.metricas_por_corrida(df, escala)
    n_sem = met.groupby("modelo")["semilla"].nunique()
    presentes = set(n_sem.index)
    excluidos = {m: int(n_sem.get(m, 0)) for m in TOP10 + EXTRA_E2
                 if n_sem.get(m, 0) < MIN_SEMILLAS}
    top = [m for m in TOP10 if m in presentes and m not in excluidos]
    for r in (BASELINE, MEDIANA):
        if r not in presentes:
            raise FileNotFoundError(f"falta la referencia {r} en {carpeta}")

    salida.mkdir(parents=True, exist_ok=True)
    met.to_csv(salida / "metricas_por_corrida.csv", index=False)
    resumen = (met.groupby("modelo").agg(semillas=("semilla", "nunique"), mae_media=("mae", "mean"),
                                         mae_de=("mae", "std"), rmse=("rmse", "mean"), mase=("mase", "mean"),
                                         auc=("auc_interrupcion", "mean"))
               .sort_values("mae_media"))
    resumen.to_csv(salida / "tabla_por_modelo.csv")

    semanal = perdida_semanal_media(df)
    f1 = f2 = pd.DataFrame(columns=["modelo", "decision"])
    if top:
        f1 = familia(semanal, met, top, BASELINE, delta)
        f2 = familia(semanal, met, top, MEDIANA, delta)
        f1.to_csv(salida / "familia_f1_frente_cnn.csv", index=False)
        f2.to_csv(salida / "familia_f2_frente_mediana.csv", index=False)

    # Global: redes con semillas (sin referencias de una sola corrida)
    redes = [m for m in REDES_E1 + EXTRA_E2 + top if m in presentes and m not in excluidos]
    tabla = met[met["modelo"].isin(redes)].pivot(index="semilla", columns="modelo", values="mae")[redes].dropna()
    fr = K.friedman_nemenyi(tabla)
    fr["iman_davenport"] = A.friedman_iman_davenport(tabla)
    mcs = A.model_confidence_set(semanal[[c for c in semanal.columns if c in redes or c in REFERENCIAS]],
                                 alfa=0.10, B=2000, largo_bloque=LARGO_BLOQUE)
    ade = adecuacion(df, redes)
    ade.to_csv(salida / "adecuacion.csv", index=False)

    res = {"delta": delta, "excluidos_por_semillas": excluidos, "top10_analizados": top,
           "friedman": fr, "mcs": mcs,
           "decisiones_f1": dict(zip(f1["modelo"], f1["decision"])),
           "decisiones_f2": dict(zip(f2["modelo"], f2["decision"]))}
    escribir_resumen(salida, resumen, f1, f2, fr, mcs, ade, delta)
    (salida / "global.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=a_json))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predicciones", type=Path)
    ap.add_argument("--salida", type=Path, default=AQUI / "resultados_e2")
    ap.add_argument("--sin-mase", action="store_true", help="no calcula la escala del MASE (no lee el panel)")
    a = ap.parse_args()
    escala = None
    if not a.sin_mase:
        sys.path.insert(0, str(AQUI.parent / "eda"))
        from ejecutar_comparacion import escala_mase_entrenamiento
        escala = escala_mase_entrenamiento()
    r = ejecutar(a.predicciones, a.salida, escala)
    print(json.dumps({k: r[k] for k in ("excluidos_por_semillas", "decisiones_f1", "decisiones_f2")},
                     indent=1, ensure_ascii=False))
    print("MCS:", r["mcs"]["conjunto"])


if __name__ == "__main__":
    main()
