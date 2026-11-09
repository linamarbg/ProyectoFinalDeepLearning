"""Corre el análisis estadístico completo sobre una carpeta de predicciones.

Uso:
    python estadistica/ejecutar_comparacion.py RUTA_PREDICCIONES [--delta 0.007] [--costo costo.csv]
                                               [--salida estadistica/resultados] [--referencias persistencia,ingenuo_estacional]

RUTA_PREDICCIONES contiene <modelo>_s<semilla>.parquet (fila, semana_t1, y_real, y_pred).
--costo: CSV con modelo, semilla, seg_entrenamiento, seg_inferencia, parametros (resultados/ de Lina).
--referencias: modelos que son referencias ingenuas (no entran al Friedman ni a la definición del
               baseline entre redes, pero sí a la comparación de cada red frente a ellas).

La escala del MASE es el MAE de la persistencia dentro del entrenamiento (semanas objetivo hasta el
2024-10-21), calculada desde datos/panel_corredores.parquet con la misma carga que el EDA.

Salidas en --salida: metricas_por_corrida.csv, tabla_comparativa.csv, comparaciones_pareadas.csv,
frente_a_referencias.csv, friedman.json, residuos.json, baseline.json, varianza.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "eda"))
import comparacion as K  # noqa: E402


def escala_mase_entrenamiento() -> float:
    import comun as C
    p = pd.read_parquet(C.PANEL, columns=["semana_t1", "tasa_t1", "base8", "ratio_t"])
    tr = p[p["semana_t1"] <= C.FIN_TRAIN]
    y = np.log1p(tr["tasa_t1"].fillna(0) / tr["base8"])
    return K.escala_mase(y, np.log1p(tr["ratio_t"]))


def a_json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predicciones", type=Path)
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--costo", type=Path, default=None)
    ap.add_argument("--salida", type=Path, default=AQUI / "resultados")
    ap.add_argument("--referencias", default="")
    ap.add_argument("--escala-mase", type=float, default=None,
                    help="escala del MASE; por defecto, persistencia en todo el entrenamiento (la de la prueba)")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    guardar = lambda nombre, obj: (a.salida / nombre).write_text(  # noqa: E731
        json.dumps(obj, ensure_ascii=False, indent=1, default=a_json), encoding="utf-8")

    df = K.leer_predicciones(a.predicciones)
    refs = [r for r in a.referencias.split(",") if r]
    redes = sorted(set(df["modelo"]) - set(refs))
    escala = a.escala_mase if a.escala_mase is not None else escala_mase_entrenamiento()
    met = K.metricas_por_corrida(df, escala)
    met.to_csv(a.salida / "metricas_por_corrida.csv", index=False)
    costo = pd.read_csv(a.costo) if a.costo else None
    tabla = K.tabla_comparativa(met, costo)
    tabla.to_csv(a.salida / "tabla_comparativa.csv", index=False)
    print(f"escala MASE ({'indicada' if a.escala_mase is not None else 'persistencia en entrenamiento'}): {escala:.4f}")
    print(tabla[["modelo", "corridas", "mae_media", "mae_de", "mae_ic_inf", "mae_ic_sup", "rmse_media", "mase_media",
                 "auc_interrupcion_media"]].round(4).to_string(index=False))

    semanal = K.perdida_semanal(df)
    if len(redes) >= 2:
        comp = K.comparaciones_pareadas(met, semanal, redes, a.delta)
        comp.to_csv(a.salida / "comparaciones_pareadas.csv", index=False)
        print(comp[["a", "b", "dm_dif_media", "dm_dm_hln", "dm_p"] + [c for c in comp if c.endswith("_holm")]].round(4).to_string(index=False))
    # Cada red frente a cada referencia ingenua (unilateral: H1 la red tiene menor pérdida)
    sem = semanal.T.groupby(level="modelo").mean().T
    filas = []
    for r in redes:
        for ref in refs:
            dm = K.diebold_mariano_hln(sem[r].to_numpy(), sem[ref].to_numpy(), alternativa="menor")
            mae_r, mae_ref = met.loc[met["modelo"] == r, "mae"].mean(), met.loc[met["modelo"] == ref, "mae"].mean()
            filas.append({"red": r, "referencia": ref, **dm, "delta_mae_%": K.reduccion_relativa(mae_ref, mae_r),
                          "ic_dif_bloques": K.bootstrap_bloques((sem[r] - sem[ref]).to_numpy())})
    if filas:
        fr = pd.DataFrame(filas)
        fr["p_holm"] = K.holm(fr["p"].to_numpy())["p_holm"].to_numpy()
        fr.to_csv(a.salida / "frente_a_referencias.csv", index=False)
        print(fr[["red", "referencia", "dif_media", "dm_hln", "p", "p_holm", "delta_mae_%"]].round(4).to_string(index=False))

    # Friedman: bloques = semillas (principal) y semanas (complementario, sobre la media de semillas)
    fried = {}
    piv = met[met["modelo"].isin(redes)].pivot(index="semilla", columns="modelo", values="mae").dropna()
    if len(redes) >= 3 and len(piv) >= 2:
        fried["bloques_semillas"] = K.friedman_nemenyi(piv)
        dif_ok = all(np.isfinite(K.comparar_pareado(piv[x], piv[y])["shapiro_p"])
                     for x, y in zip(piv.columns, piv.columns[1:]))
        if dif_ok and len(piv) >= 3:
            fried["anova_medidas_repetidas"] = K.anova_medidas_repetidas(piv)
    if len(redes) >= 3:
        fried["bloques_semanas"] = K.friedman_nemenyi(sem[redes])
    guardar("friedman.json", fried)

    # Residuos de cada modelo (residuo semanal medio): Ljung–Box y BDS
    res = {}
    for m in sorted(df["modelo"].unique()):
        r = K.residuos_semanales(df, m)
        lb = K.ljung_box(r.to_numpy(), rezagos=[k for k in (1, 4, 8, 13) if k < len(r) // 2])
        res[m] = {"ljung_box": lb.reset_index(names="rezago").to_dict("records"),
                  "bds": K.bds_residuos(r.to_numpy()).to_dict("records") if len(r) >= 20 else None,
                  "sesgo_medio": float(r.mean())}
    guardar("residuos.json", res)

    if redes:
        t_redes = tabla[tabla["modelo"].isin(redes)].reset_index(drop=True)
        b = K.definir_baseline(t_redes, met[met["modelo"].isin(redes)], a.delta)
        guardar("baseline.json", {"modelo": b.modelo, "mae_media": b.mae_media, "mae_de": b.mae_de, "mae_ic95_t": b.mae_ic,
                                  "mde_entre_semillas": b.mde_entre_semillas, "delta": b.delta,
                                  "reducciones": b.reducciones.to_dict("records")})
        guardar("varianza.json", K.descomponer_varianza(met[met["modelo"].isin(redes)]))
    print("resultados en", a.salida)


if __name__ == "__main__":
    main()
