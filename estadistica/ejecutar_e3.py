"""Análisis confirmatorio del Entregable 3: el modelo original frente a la familia (experiments/protocolo.md, sección 7).

Uso:
    python estadistica/ejecutar_e3.py RUTA_PRUEBA [--original original] [--salida estadistica/resultados_e3]
                                      --n-ajuste N --n-eval N [--semillas-minimas 12] [--sin-mase]

RUTA_PRUEBA tiene las corridas de 2025 en el formato <modelo>_s<semilla>.parquet (como en el E2), más las
del modelo original (`original_s<semilla>.parquet`, o el nombre que se pase con --original).

Qué calcula, en el orden del protocolo:
    * Familia confirmatoria principal: el original frente a cada uno de los 15 rivales (Top 10, MLP,
      CNN y LSTM del E1, MLP del E2 y lineal). Tres pruebas por contraste:
        1. t pareada sobre el MAE de 2025 por semilla (con Shapiro–Wilk de las diferencias);
        2. Diebold–Mariano con HLN sobre la pérdida absoluta de las 52 semanas (promedio de semillas);
        3. bootstrap de bloques circulares de 4 semanas (B = 10 000) de la diferencia semanal: p
           bilateral por percentil e IC 95 %.
      Holm sobre los 15 en cada prueba; la decisión usa el mayor de los tres p de Holm (sección 8.7.1
      del enunciado: decide la prueba que menos rechaza).
    * Un contraste «supera» si la diferencia media (original − rival) es negativa, el mayor p de Holm es
      menor que 0,05, la cota superior del IC 95 % por bloques está por debajo de −δ y |δ de Cliff| ≥ 0,147
      o |dz| ≥ 0,2. R3 (condiciones 1 a 3 del protocolo) exige que los 15 contrastes superen.
    * Condición 6, sensibilidad: Wilcoxon por semillas con Holm, t de Nadeau–Bengio (obligatoria:
      --n-ajuste y --n-eval) y la t pareada solo con las semillas 1 a 8. Si alguna cambia la decisión
      de un contraste, la conclusión se informa como no robusta. Sin Nadeau–Bengio, la condición 6
      queda como no evaluada y R3 no se declara.
    * Semillas: todos los modelos deben tener exactamente el mismo conjunto de semillas, con al menos
      las del protocolo (12 en el panel). Si no, el script falla en vez de usar las comunes en silencio.
    * Global: Model Confidence Set (α = 0,10) con el original incluido, y Friedman con Iman–Davenport y
      Nemenyi sobre las semillas como bloques.
    * Potencia observada: σd por contraste, potencia para detectar δ con α/m, potencia conjunta y
      diferencia mínima detectable con potencia 0,90. Para leer los no concluyentes: TOST y ROPE con ±δ.
    * Condición 4 (`consistencia_por_conjunto`): dentro de cada conjunto adicional, MAE medio y
      contrastes por semillas (t pareada con Holm sobre los rivales del conjunto). Exige el menor MAE
      medio en el número de conjuntos que fija el protocolo, sin ser significativamente peor que ningún
      rival en ninguno.
    * Entre conjuntos (`entre_conjuntos`): Friedman con Iman–Davenport, Wilcoxon-Holm del original
      frente a cada rival y la prueba bayesiana de rangos con signo con ROPE. Con 3 o 4 conjuntos el
      Wilcoxon no puede rechazar (p mínimo 0,25 o 0,125); se informa, pero no decide la condición 4.

La condición 5 (adecuación) se calcula con `ejecutar_e2.adecuacion`, que este script también corre para
el original.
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
import ejecutar_e2 as E2  # noqa: E402

DELTA = 0.0032
ALFA = 0.05
POTENCIA = 0.90
CLIFF_MIN = 0.147
DZ_MIN = 0.2
B_BOOT = 10_000
LARGO_BLOQUE = 4
RIVALES = E2.TOP10 + E2.REDES_E1 + E2.EXTRA_E2 + ["lineal"]   # m = 15
SEMILLAS_E2 = list(range(1, 9))
SEMILLAS_PROTOCOLO = 12


def bootstrap_p_bloques(d: np.ndarray, largo_bloque: int = LARGO_BLOQUE, B: int = B_BOOT,
                        semilla: int = 42) -> dict:
    """p bilateral e IC 95 % percentil de la media de `d` con bootstrap de bloques circulares."""
    d = np.asarray(d, float)
    T = len(d)
    rng = np.random.default_rng(semilla)
    n_bloques = int(np.ceil(T / largo_bloque))
    base = np.arange(largo_bloque)
    inicios = rng.integers(0, T, (B, n_bloques))
    idx = ((inicios[:, :, None] + base[None, None, :]) % T).reshape(B, -1)[:, :T]
    medias = d[idx].mean(axis=1)
    # (k + 1)/(B + 1) en cada cola: el p de un bootstrap nunca es 0 exacto.
    p = 2 * min((np.sum(medias >= 0) + 1) / (B + 1), (np.sum(medias <= 0) + 1) / (B + 1))
    return {"p": float(min(1.0, p)), "ic95": (float(np.quantile(medias, 0.025)), float(np.quantile(medias, 0.975)))}


def mde(sd: float, n: int, m: int, potencia: float = POTENCIA, alfa: float = ALFA) -> float:
    """Diferencia mínima detectable por la t pareada bilateral con α/m (aproximación normal con gl)."""
    if not np.isfinite(sd) or n < 2:
        return np.nan
    t_a = stats.t.ppf(1 - alfa / m / 2, n - 1)
    t_b = stats.t.ppf(potencia, n - 1)
    return float((t_a + t_b) * sd / np.sqrt(n))


def exigir_semillas(met: pd.DataFrame, modelos: list[str], minimo: int = SEMILLAS_PROTOCOLO) -> list[int]:
    """Todos los modelos con el mismo conjunto de semillas y al menos `minimo`. Devuelve las semillas.

    Raises
    ------
    ValueError
        Si algún modelo tiene otras semillas o hay menos de las del protocolo.
    """
    por_modelo = {m: frozenset(met.loc[met["modelo"] == m, "semilla"]) for m in modelos}
    distintos = sorted({s for s in por_modelo.values()}, key=len)
    if len(distintos) > 1:
        detalle = {m: sorted(s) for m, s in por_modelo.items() if s != distintos[-1]}
        raise ValueError(f"Los modelos no tienen las mismas semillas: {detalle} frente a {sorted(distintos[-1])}.")
    semillas = sorted(distintos[0])
    if len(semillas) < minimo:
        raise ValueError(f"Hay {len(semillas)} semillas y el protocolo exige {minimo}.")
    return semillas


def t_pareada(dif_semillas: np.ndarray) -> dict:
    d = np.asarray(dif_semillas, float)
    if len(d) < 3 or np.all(d == d[0]):
        return {"p": np.nan, "shapiro_p": np.nan}
    return {"p": float(stats.ttest_1samp(d, 0.0).pvalue), "shapiro_p": float(stats.shapiro(d).pvalue)}


def contraste(o: str, r: str, semanal: pd.DataFrame, mae: pd.DataFrame, delta: float,
              n_ajuste: int | None, n_eval: int | None) -> dict:
    comunes = mae[[o, r]].dropna().index
    ds = (mae.loc[comunes, o] - mae.loc[comunes, r]).to_numpy()
    lo, lr = semanal[o].to_numpy(), semanal[r].to_numpy()
    dw = lo - lr
    tp = t_pareada(ds)
    dm = K.diebold_mariano_hln(lo, lr)
    bb = bootstrap_p_bloques(dw)
    w = stats.wilcoxon(ds) if len(ds) > 1 and np.any(ds != 0) else None
    s8 = [s for s in comunes if s in SEMILLAS_E2]
    fila = {"rival": r, "semillas": len(comunes), "dif_media_semillas": float(ds.mean()),
            "dif_media_semanal": float(dw.mean()), "de_dif_semillas": float(ds.std(ddof=1)) if len(ds) > 1 else np.nan,
            "p_t": tp["p"], "shapiro_p": tp["shapiro_p"], "p_dm": dm["p"], "dm_hln": dm["dm_hln"],
            "p_bootstrap": bb["p"], "ic95_inf": bb["ic95"][0], "ic95_sup": bb["ic95"][1],
            "cliff_delta": K.cliff_delta(mae.loc[comunes, o].to_numpy(), mae.loc[comunes, r].to_numpy()),
            "cohen_dz": K.cohen_dz(ds), "prob_superioridad": K.prob_superioridad(ds),
            "p_wilcoxon_semillas": float(w.pvalue) if w else 1.0,
            "p_t_semillas_1_8": t_pareada((mae.loc[s8, o] - mae.loc[s8, r]).to_numpy())["p"]}
    if len(ds) > 1:
        tost = K.tost_pareado(ds, delta)
        rope = K.rope_bayesiano(ds, delta)
        fila.update({"p_tost": tost["tost_p"], "equivalente_tost": tost["equivalente"],
                     "rope_p_original_mejor": rope["p_izq"], "rope_p_equivalente": rope["p_rope"],
                     "rope_p_rival_mejor": rope["p_der"]})
    if n_ajuste and n_eval and len(ds) > 1:
        fila["p_nadeau_bengio"] = K.t_nadeau_bengio(ds, n_ajuste, n_eval)["p"]
    return fila


def supera(fila: pd.Series, delta: float, p_col: str = "p_max_holm") -> bool:
    efecto = abs(fila["cliff_delta"]) >= CLIFF_MIN or abs(fila["cohen_dz"]) >= DZ_MIN
    return bool(fila["dif_media_semillas"] < 0 and fila["dif_media_semanal"] < 0 and fila[p_col] < ALFA
                and fila["ic95_sup"] < -delta and efecto)


def familia_principal(semanal: pd.DataFrame, met: pd.DataFrame, original: str, rivales: list[str],
                      delta: float = DELTA, n_ajuste: int | None = None, n_eval: int | None = None) -> pd.DataFrame:
    mae = met.pivot(index="semilla", columns="modelo", values="mae")
    t = pd.DataFrame([contraste(original, r, semanal, mae, delta, n_ajuste, n_eval) for r in rivales])
    for c in ["p_t", "p_dm", "p_bootstrap", "p_wilcoxon_semillas", "p_t_semillas_1_8", "p_nadeau_bengio"]:
        if c in t:
            t[c + "_holm"] = K.holm(t[c].fillna(1.0).to_numpy())["p_holm"].to_numpy()
    t["p_max_holm"] = t[["p_t_holm", "p_dm_holm", "p_bootstrap_holm"]].max(axis=1)
    t["prueba_que_menos_rechaza"] = t[["p_t_holm", "p_dm_holm", "p_bootstrap_holm"]].idxmax(axis=1).str[2:-5]
    t["supera"] = t.apply(supera, axis=1, delta=delta)
    # Condición 6: misma regla cambiando la prueba de semillas por cada alternativa.
    alternativas = {"wilcoxon": "p_wilcoxon_semillas_holm", "semillas_1_8": "p_t_semillas_1_8_holm",
                    "nadeau_bengio": "p_nadeau_bengio_holm"}
    for nombre, col in alternativas.items():
        if col in t:
            t["_p"] = t[["p_dm_holm", "p_bootstrap_holm", col]].max(axis=1)
            t[f"supera_con_{nombre}"] = t.apply(supera, axis=1, delta=delta, p_col="_p")
    t = t.drop(columns="_p", errors="ignore")
    m = len(rivales)
    t["mde_090"] = [mde(sd, n, m) for sd, n in zip(t["de_dif_semillas"], t["semillas"])]
    t["potencia_delta"] = [K.potencia_t_pareada(sd, n, delta, ALFA / m) if np.isfinite(sd) and sd > 0 else np.nan
                           for sd, n in zip(t["de_dif_semillas"], t["semillas"])]
    return t


def veredicto(t: pd.DataFrame, mae: pd.DataFrame, original: str) -> dict:
    medias = mae.mean()
    sens = [f"supera_con_{n}" for n in ("wilcoxon", "semillas_1_8", "nadeau_bengio")]
    faltan = [c for c in sens if c not in t]
    robusto = None if faltan else all((t[c] == t["supera"]).all() for c in sens)
    cond1 = bool(all(medias[original] < medias[r] for r in t["rival"]))
    cond2_3 = bool(t["supera"].all())
    return {"condicion_1_media_menor": cond1, "condiciones_2_y_3_contrastes": cond2_3,
            "contrastes_superados": int(t["supera"].sum()), "contrastes": int(len(t)),
            "condicion_6_robusta": robusto if robusto is not None else "no evaluada",
            "r3_principal": bool(cond1 and cond2_3 and robusto is True),
            "potencia_conjunta_delta": float(t["potencia_delta"].prod()),
            "nota": "R3 completa exige además las condiciones 4 (conjuntos adicionales) y 5 (adecuación)."
                    + (f" Condición 6 no evaluada: faltan {faltan}." if faltan else "")}


# ------------------------------------------------------------------------------------------------
# Entre conjuntos de datos (sección 8.3 del enunciado)
# ------------------------------------------------------------------------------------------------

def rangos_con_signo_bayes(d: np.ndarray, rope: float, n_muestras: int = 50_000, semilla: int = 42) -> dict:
    """Prueba bayesiana de rangos con signo (Benavoli et al., 2017) sobre diferencias por conjunto.

    d = métrica del original − métrica del rival (negativo: el original es mejor). Se agrega la
    pseudo-observación 0 con peso del previo de Dirichlet y se muestrean pesos Dirichlet(1, …, 1).
    Devuelve P(original mejor), P(práctica equivalencia) y P(rival mejor).
    """
    z = np.concatenate([[0.0], np.asarray(d, float)])
    rng = np.random.default_rng(semilla)
    w = rng.dirichlet(np.ones(len(z)), n_muestras)
    s = z[:, None] + z[None, :]
    izq, cen, der = (s < -2 * rope), (np.abs(s) <= 2 * rope), (s > 2 * rope)
    pares = np.triu(np.ones_like(s, bool))
    gana = np.einsum("bi,bj,ij->b", w, w, (izq & pares).astype(float))
    empata = np.einsum("bi,bj,ij->b", w, w, (cen & pares).astype(float))
    pierde = np.einsum("bi,bj,ij->b", w, w, (der & pares).astype(float))
    gana_max = np.stack([gana, empata, pierde]).argmax(axis=0)
    return {"p_original_mejor": float(np.mean(gana_max == 0)), "p_equivalente": float(np.mean(gana_max == 1)),
            "p_rival_mejor": float(np.mean(gana_max == 2))}


def entre_conjuntos(tabla: pd.DataFrame, original: str, rope_relativo: float = 0.01) -> dict:
    """`tabla`: conjuntos × modelos con el MAE medio relativo a la mediana de cada conjunto (sin escala)."""
    fr = A.friedman_iman_davenport(tabla)
    filas = []
    for r in [c for c in tabla.columns if c != original]:
        d = (tabla[original] - tabla[r]).to_numpy()
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        filas.append({"rival": r, "dif_media": float(d.mean()), "p_wilcoxon": p,
                      "mejor_en": int((d < 0).sum()), **rangos_con_signo_bayes(d, rope_relativo)})
    t = pd.DataFrame(filas)
    t["p_wilcoxon_holm"] = K.holm(t["p_wilcoxon"].to_numpy())["p_holm"].to_numpy()
    return {"friedman_iman_davenport": fr, "pares": t}


def consistencia_por_conjunto(mae_por_conjunto: dict[str, pd.DataFrame], original: str,
                              minimo_mejor: int, alfa: float = ALFA) -> dict:
    """Condición 4 dentro de cada conjunto adicional.

    `mae_por_conjunto[c]`: semillas × modelos con el MAE de la prueba de c. En cada conjunto todos los
    modelos deben tener las mismas semillas (sin huecos en la tabla), y se prueba si
    el original es significativamente peor que algún rival: t pareada sobre (original − rival) con Holm
    sobre los rivales del conjunto; peor = diferencia media > 0 y p de Holm < α.
    """
    filas = []
    for c, mae in mae_por_conjunto.items():
        mae = mae.dropna(how="all")
        if mae.isna().any().any():
            raise ValueError(f"{c}: hay modelos sin todas las semillas; la familia no admite exclusiones.")
        rivales = [m for m in mae.columns if m != original]
        d = {r: (mae[original] - mae[r]).to_numpy() for r in rivales}
        p = [t_pareada(d[r])["p"] for r in rivales]
        ph = K.holm(np.nan_to_num(np.asarray(p, float), nan=1.0))["p_holm"].to_numpy()
        for r, pr, prh in zip(rivales, p, ph):
            filas.append({"conjunto": c, "rival": r, "semillas": len(mae), "dif_media": float(d[r].mean()),
                          "p_t": pr, "p_t_holm": float(prh),
                          "original_peor": bool(d[r].mean() > 0 and prh < alfa)})
    t = pd.DataFrame(filas)
    mejor = {c: bool(mae_por_conjunto[c].mean().idxmin() == original) for c in mae_por_conjunto}
    peor = t.groupby("conjunto")["original_peor"].any().to_dict()
    cumple = sum(mejor.values()) >= minimo_mejor and not any(peor.values())
    return {"pares": t, "mejor_mae_medio": mejor, "significativamente_peor": peor,
            "minimo_mejor": minimo_mejor, "condicion_4": bool(cumple)}


def escribir_resumen(salida: Path, t: pd.DataFrame, ver: dict, mcs: dict, fr: dict, original: str) -> None:
    f = lambda x: f"{x:.2g}" if isinstance(x, float) else str(x)  # noqa: E731
    lineas = [f"# Análisis confirmatorio del Entregable 3: {original} frente a la familia", "",
              f"Generado por `estadistica/ejecutar_e3.py`. δ = {DELTA}. Diferencia = original − rival "
              "(negativa: el original es mejor).", "",
              "| Rival | Semillas | Dif. (semillas) | IC 95 % bloques | p t | p DM | p bootstrap | máx. p Holm "
              "| Cliff | dz | MDE 0,90 | Supera |", "|" + " --- |" * 12]
    for _, r in t.iterrows():
        lineas.append(f"| {r['rival']} | {r['semillas']} | {r['dif_media_semillas']:+.5f} | "
                      f"{r['ic95_inf']:+.5f} a {r['ic95_sup']:+.5f} | {f(r['p_t'])} | {f(r['p_dm'])} | "
                      f"{f(r['p_bootstrap'])} | {f(r['p_max_holm'])} | {r['cliff_delta']:+.2f} | "
                      f"{r['cohen_dz']:+.2f} | {r['mde_090']:.5f} | {'sí' if r['supera'] else 'no'} |")
    lineas += ["", "## Veredicto", ""] + [f"- {k}: {v}" for k, v in ver.items()]
    lineas += ["", "## Global", "", f"- Model Confidence Set (α = 0,10): {', '.join(mcs['conjunto'])}.",
               f"- Friedman con Iman–Davenport (semillas como bloques): F = {fr['F']:.2f}, p = {fr['p_F']:.2g}.",
               f"- Nemenyi: diferencia crítica de rangos {fr['nemenyi_dc']:.2f}; rango medio del original "
               f"{fr['rango_original']:.2f}.",
               "", "## Potencia y no concluyentes", "",
               "| Rival | Potencia para δ (α/m) | p TOST ±δ | ROPE: P(orig. mejor) | P(equiv.) | P(rival mejor) |",
               "|" + " --- |" * 6]
    for _, r in t.iterrows():
        lineas.append(f"| {r['rival']} | {r['potencia_delta']:.2f} | {f(r['p_tost'])} | "
                      f"{r['rope_p_original_mejor']:.2f} | {r['rope_p_equivalente']:.2f} | {r['rope_p_rival_mejor']:.2f} |")
    lineas += ["", f"Potencia conjunta para δ: {ver['potencia_conjunta_delta']:.2f}."]
    (salida / "resumen.md").write_text("\n".join(lineas) + "\n")


def ejecutar(carpeta: Path, salida: Path, original: str = "original", escala: float | None = None,
             delta: float = DELTA, n_ajuste: int | None = None, n_eval: int | None = None,
             semillas_minimas: int = SEMILLAS_PROTOCOLO) -> dict:
    if not (n_ajuste and n_eval):
        raise ValueError("La condición 6 exige la t de Nadeau–Bengio: da n_ajuste y n_eval.")
    df = K.leer_predicciones(carpeta)
    met = K.metricas_por_corrida(df, escala)
    presentes = set(met["modelo"])
    faltan = [m for m in [original] + RIVALES if m not in presentes]
    if faltan:
        raise FileNotFoundError(f"faltan corridas de {faltan} en {carpeta}; la familia no admite exclusiones")
    met = met[met["modelo"].isin([original] + RIVALES)]
    semillas = exigir_semillas(met, [original] + RIVALES, semillas_minimas)
    salida.mkdir(parents=True, exist_ok=True)
    met.to_csv(salida / "metricas_por_corrida.csv", index=False)
    semanal = E2.perdida_semanal_media(df)
    t = familia_principal(semanal, met, original, RIVALES, delta, n_ajuste, n_eval)
    t.to_csv(salida / "familia_principal.csv", index=False)
    mae = met.pivot(index="semilla", columns="modelo", values="mae")
    ver = veredicto(t, mae, original)
    modelos = [original] + RIVALES
    mcs = A.model_confidence_set(semanal[modelos], alfa=0.10, B=2000, largo_bloque=LARGO_BLOQUE)
    tabla = mae[modelos].dropna()
    fr = A.friedman_iman_davenport(tabla)
    ne = K.friedman_nemenyi(tabla)
    fr.update({"nemenyi_dc": ne["diferencia_critica"], "rango_original": ne["rangos_medios"][original],
               "nemenyi_original": [p for p in ne["pares"] if original in (p["a"], p["b"])]})
    ade = E2.adecuacion(df, [original])
    ade.to_csv(salida / "adecuacion_original.csv", index=False)
    res = {"delta": delta, "original": original, "rivales": RIVALES, "m": len(RIVALES), "semillas": semillas,
           "veredicto": ver, "mcs": mcs, "friedman_iman_davenport": fr,
           "original_en_mcs": original in mcs["conjunto"]}
    escribir_resumen(salida, t, ver, mcs, fr, original)
    (salida / "global.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=E2.a_json))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predicciones", type=Path)
    ap.add_argument("--original", default="original")
    ap.add_argument("--salida", type=Path, default=AQUI / "resultados_e3")
    ap.add_argument("--n-ajuste", type=int, required=True, help="filas de ajuste, para la t de Nadeau–Bengio")
    ap.add_argument("--n-eval", type=int, required=True, help="filas de evaluación, para la t de Nadeau–Bengio")
    ap.add_argument("--semillas-minimas", type=int, default=SEMILLAS_PROTOCOLO)
    ap.add_argument("--sin-mase", action="store_true")
    a = ap.parse_args()
    escala = None
    if not a.sin_mase:
        sys.path.insert(0, str(AQUI.parent / "eda"))
        from ejecutar_comparacion import escala_mase_entrenamiento
        escala = escala_mase_entrenamiento()
    r = ejecutar(a.predicciones, a.salida, a.original, escala, n_ajuste=a.n_ajuste, n_eval=a.n_eval,
                semillas_minimas=a.semillas_minimas)
    print(json.dumps(r["veredicto"], indent=1, ensure_ascii=False))
    print("MCS:", r["mcs"]["conjunto"])


if __name__ == "__main__":
    main()
