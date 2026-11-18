"""Auditoría formal de fuga (sección 10.1 del enunciado del Entregable 2).

Cada verificación devuelve un diccionario con `ok` (criterio de aprobación), las cifras y el criterio.
Las verificaciones solo leen covariables y fechas de la prueba, nunca su objetivo. Las que necesitan
el objetivo (fuga por atributos, etiquetas permutadas, adversarial con covariables) usan solo
entrenamiento y validación.

Uso:
    python auditoria/auditar_fuga.py [--rapido]
Salida: auditoria/resultados/auditoria_fuga.json y auditoria_fuga.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from config import (COVARIABLES, COVARIABLES_LOG, FIN_TRAIN, HUECO, INICIO_TEST, UMBRAL_Y)  # noqa: E402

PROHIBIDAS = {"tasa_t1", "ratio_t1", "interrupcion_t1", "y_reg"}
CALENDARIO = ["sem_sin", "sem_cos", "festivos_t1"]
UMBRAL_R2_ATRIBUTO = 0.30        # fijado a priori: R2 univariado sospechoso
TOLERANCIA_CASI_DUP = 0.01       # fijado a priori: fracción tolerada de casi duplicados
DIST_CASI_DUP = 1e-3             # distancia en el espacio estandarizado de covariables
AUC_ADVERSARIAL_MAX = 0.60       # fijado a priori: por encima, hay desplazamiento a tratar


def _clave_corredor(p: pd.DataFrame) -> pd.Series:
    return p["mercado"].astype(str) + "|" + p["cod_mpio"].astype(str)


def fuga_temporal(train: pd.DataFrame, test: pd.DataFrame, embargo_sem: int = HUECO) -> dict:
    """Orden estricto y embargo igual al horizonte de la base (8 semanas)."""
    max_tr, min_te = train["semana_t1"].max(), test["semana_t1"].min()
    hueco = int((min_te - max_tr).days // 7)
    # Información usada por la fila de prueba más temprana: semana t = semana_t1 - 7 días.
    max_info_tr = train["semana_t1"].max()
    causal = bool(((train["semana_t1"] - train["semana"]).dt.days == 7).all()
                  and ((test["semana_t1"] - test["semana"]).dt.days == 7).all())
    return {"ok": bool(max_tr < min_te and hueco >= embargo_sem and causal),
            "max_train": str(max_tr.date()), "min_test": str(min_te.date()),
            "hueco_semanas": hueco, "embargo_exigido": embargo_sem,
            "semana_t1_igual_t_mas_7d": causal, "max_info_train": str(max_info_tr.date()),
            "criterio": "orden estricto y hueco >= embargo"}


def interseccion_corredores(train: pd.DataFrame, test: pd.DataFrame, min_semanas: int = 52) -> dict:
    """La partición es cronológica, no por corredor: la intersección es no vacía por diseño.

    El criterio del enunciado (intersección vacía) no aplica a un modelo global de series de
    tiempo con partición temporal. Se reporta la intersección y cuántos corredores de prueba tienen
    historia suficiente, para declarar el desvío de forma explícita.
    """
    ct, cs = set(_clave_corredor(train)), set(_clave_corredor(test))
    inter = ct & cs
    hist = _clave_corredor(train).value_counts()
    con_hist = sum(1 for c in cs if hist.get(c, 0) >= min_semanas)
    return {"ok": True, "aplica": False,
            "corredores_train": len(ct), "corredores_test": len(cs), "interseccion": len(inter),
            "solo_en_test": len(cs - ct), "test_con_historia": con_hist,
            "frac_test_con_historia": round(con_hist / max(len(cs), 1), 4),
            "criterio": "no aplica: partición temporal; se declara como desvío del criterio 10.1"}


def _huella_fila(df: pd.DataFrame, columnas: list[str]) -> pd.Series:
    """Huella de 64 bits de la fila canónica (los reales se redondean a 10 decimales)."""
    d = df[columnas].copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(10)
    return pd.util.hash_pandas_object(d, index=False)


def duplicados_exactos(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Colisiones de la fila canónica (covariables) entre particiones. La semana va en la clave."""
    cols = ["mercado", "cod_mpio", "semana_t1"] + COVARIABLES
    h_tr, h_te = set(_huella_fila(train, cols)), set(_huella_fila(test, cols))
    col = len(h_tr & h_te)
    dup_internos = int(train.duplicated(["mercado", "cod_mpio", "semana_t1"]).sum()
                       + test.duplicated(["mercado", "cod_mpio", "semana_t1"]).sum())
    return {"ok": col == 0 and dup_internos == 0, "colisiones": col,
            "duplicados_clave_dentro": dup_internos, "criterio": "cero colisiones entre particiones"}


def casi_duplicados(train: pd.DataFrame, test: pd.DataFrame, n_muestra: int = 5000,
                    semilla: int = 42) -> dict:
    """Fracción de filas de prueba con vecino en train a distancia < DIST_CASI_DUP (covariables
    estandarizadas con train). Se excluyen las covariables de calendario, que cambian por semana."""
    from sklearn.neighbors import NearestNeighbors
    cols = [c for c in COVARIABLES if c not in CALENDARIO]
    mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
    Xtr = ((train[cols] - mu) / sd).fillna(0).to_numpy()
    rng = np.random.default_rng(semilla)
    m = min(n_muestra, len(test))
    Xte = ((test[cols].iloc[rng.choice(len(test), m, replace=False)] - mu) / sd).fillna(0).to_numpy()
    sub = Xtr[rng.choice(len(Xtr), min(200_000, len(Xtr)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=1).fit(sub).kneighbors(Xte)
    frac = float((d[:, 0] < DIST_CASI_DUP).mean())
    return {"ok": frac <= TOLERANCIA_CASI_DUP, "fraccion_casi_duplicados": round(frac, 4),
            "muestra_test": m, "umbral_distancia": DIST_CASI_DUP, "tolerancia": TOLERANCIA_CASI_DUP,
            "nota": "muestra de filas de prueba contra una submuestra de train; solo covariables",
            "criterio": "fracción por debajo de la tolerancia declarada"}


def fuga_por_transformaciones(panel: pd.DataFrame) -> dict:
    """Prueba automática: alterar la prueba no puede cambiar nada de lo ajustado en train."""
    from datos import particion
    from ventanas import Transformador
    train, _ = particion(panel)
    fil = np.arange(len(train))
    a = Transformador().ajustar(train, fil)
    alterado = panel.copy()
    mascara = alterado["semana_t1"] >= INICIO_TEST
    for c in COVARIABLES:
        alterado.loc[mascara, c] = alterado.loc[mascara, c] * 7.0 + 123.0
    tr2, _ = particion(alterado)
    b = Transformador().ajustar(tr2, np.arange(len(tr2)))
    iguales = bool(np.allclose(a.media, b.media) and np.allclose(a.desvio, b.desvio)
                   and np.allclose(a.mediana, b.mediana, equal_nan=True))
    return {"ok": iguales, "criterio": "estadísticos del Transformador idénticos si se altera la prueba"}


def covariables_permitidas() -> dict:
    mal = sorted((set(COVARIABLES) | set(COVARIABLES_LOG)) & PROHIBIDAS)
    return {"ok": not mal, "columnas_prohibidas_en_entrada": mal,
            "criterio": "ninguna columna derivada del objetivo en la lista de entrada"}


def fuga_por_atributos(train: pd.DataFrame, y: str = "y_reg") -> dict:
    """R2 univariado de cada atributo contra el objetivo, solo en entrenamiento (spearman^2)."""
    filas = []
    for c in list(COVARIABLES) + list(COVARIABLES_LOG):
        x = train[c]
        ok = x.notna() & train[y].notna()
        if ok.sum() < 100 or x[ok].nunique() < 2:
            continue
        r = x[ok].rank().corr(train.loc[ok, y].rank())
        filas.append((c, round(float(r) ** 2, 4)))
    filas.sort(key=lambda t: -t[1])
    sosp = [f for f in filas if f[1] > UMBRAL_R2_ATRIBUTO]
    return {"ok": not sosp, "umbral_r2": UMBRAL_R2_ATRIBUTO, "sospechosos": sosp,
            "top5": filas[:5], "criterio": "ningún atributo con R2 sospechoso sin justificación causal"}


def validacion_adversarial(train: pd.DataFrame, test: pd.DataFrame, B: int = 100,
                           n: int = 40_000, semilla: int = 42, sin_calendario: bool = True) -> dict:
    """Clasificador que separa train de prueba con covariables. AUC en una partición 50/50 de las
    propias muestras, y valor p por permutación de las etiquetas de partición."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    cols = [c for c in COVARIABLES if not (sin_calendario and c in CALENDARIO)]
    rng = np.random.default_rng(semilla)
    a = train.iloc[rng.choice(len(train), min(n, len(train)), replace=False)][cols]
    b = test.iloc[rng.choice(len(test), min(n, len(test)), replace=False)][cols]
    X = pd.concat([a, b]).to_numpy(dtype=float)
    z = np.r_[np.zeros(len(a)), np.ones(len(b))]
    Xa, Xb, za, zb = train_test_split(X, z, test_size=0.5, stratify=z, random_state=semilla)

    m0 = HistGradientBoostingClassifier(max_iter=100, random_state=semilla).fit(Xa, za)
    obs = roc_auc_score(zb, m0.predict_proba(Xb)[:, 1])
    nulos = []
    for i in range(B):
        r = np.random.default_rng(1000 + i)
        pa, perm_b = r.permutation(za), r.permutation(zb)
        m = HistGradientBoostingClassifier(max_iter=30, random_state=i).fit(Xa, pa)
        nulos.append(roc_auc_score(perm_b, m.predict_proba(Xb)[:, 1]))
    p = (1 + np.sum(np.array(nulos) >= obs)) / (B + 1)
    # AUC univariado por covariable (cuáles separan las particiones) y AUC sin las que más separan.
    uni = {}
    for c in cols:
        u = np.r_[a[c].to_numpy(float), b[c].to_numpy(float)]
        ok = ~np.isnan(u)
        v = roc_auc_score(z[ok], u[ok]) if len(np.unique(z[ok])) > 1 else 0.5
        uni[c] = round(float(max(v, 1 - v)), 4)
    top = sorted(uni.items(), key=lambda t: -t[1])
    fuera = [c for c, v in top if v >= 0.7]
    resto = [c for c in cols if c not in fuera]
    X2 = pd.concat([a[resto], b[resto]]).to_numpy(dtype=float)
    X2a, X2b, z2a, z2b = train_test_split(X2, z, test_size=0.5, stratify=z, random_state=semilla)
    m2 = HistGradientBoostingClassifier(max_iter=100, random_state=semilla).fit(X2a, z2a)
    auc_resto = roc_auc_score(z2b, m2.predict_proba(X2b)[:, 1])
    return {"ok": obs <= AUC_ADVERSARIAL_MAX, "auc": round(float(obs), 4), "p_permutacion": round(float(p), 4),
            "B": B, "sin_calendario": sin_calendario, "umbral_auc": AUC_ADVERSARIAL_MAX,
            "auc_univariado_top5": top[:5], "covariables_con_auc_ge_0_7": fuera,
            "auc_sin_esas_covariables": round(float(auc_resto), 4),
            "criterio": "AUC <= umbral, o diferencia explicada y tratada (se documenta en el informe)"}


def etiquetas_permutadas(train: pd.DataFrame, semilla: int = 42) -> dict:
    """Sanidad: con y permutada por semana-bloque, la validación temporal no debe mejorar la mediana."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    cols = [c for c in COVARIABLES]
    cut = train["semana_t1"].quantile(0.8)
    tr, va = train[train["semana_t1"] <= cut - pd.Timedelta(weeks=HUECO)], train[train["semana_t1"] > cut]
    rng = np.random.default_rng(semilla)
    idx = rng.choice(len(tr), min(200_000, len(tr)), replace=False)
    y_perm = rng.permutation(tr["y_reg"].to_numpy()[idx])
    m = HistGradientBoostingRegressor(max_iter=100, random_state=semilla).fit(tr[cols].iloc[idx], y_perm)
    mae = float(np.abs(va["y_reg"] - m.predict(va[cols])).mean())
    mae_med = float(np.abs(va["y_reg"] - np.median(tr["y_reg"])).mean())
    return {"ok": mae >= mae_med * 0.98, "mae_permutado": round(mae, 4), "mae_mediana": round(mae_med, 4),
            "criterio": "con etiquetas permutadas el MAE no mejora la mediana (tolerancia 2 %)"}


def contrato_datos(panel: pd.DataFrame) -> dict:
    """Esquema mínimo: tipos, rangos y faltantes de las covariables, calculado solo en train."""
    from datos import particion
    train, _ = particion(panel)
    esquema = {}
    for c in COVARIABLES + COVARIABLES_LOG:
        s = train[c]
        esquema[c] = {"dtype": str(s.dtype), "min": float(s.min()), "max": float(s.max()),
                      "faltantes": round(float(s.isna().mean()), 5)}
    return esquema


def ejecutar(rapido: bool = False) -> dict:
    from datos import cargar_panel, particion
    panel = cargar_panel(incluir_prueba=True)
    train, test = particion(panel)
    res = {
        "fuga_temporal": fuga_temporal(train, test),
        "interseccion_corredores": interseccion_corredores(train, test),
        "duplicados_exactos": duplicados_exactos(train, test),
        "casi_duplicados": casi_duplicados(train, test),
        "fuga_por_transformaciones": fuga_por_transformaciones(panel),
        "covariables_permitidas": covariables_permitidas(),
        "fuga_por_atributos": fuga_por_atributos(train),
        "validacion_adversarial": validacion_adversarial(train, test, B=20 if rapido else 100),
        "etiquetas_permutadas": etiquetas_permutadas(train),
    }
    res["contrato_datos"] = contrato_datos(panel)
    res["resumen"] = {k: v["ok"] for k, v in res.items() if isinstance(v, dict) and "ok" in v}
    return res


def a_markdown(res: dict) -> str:
    L = ["# Auditoría de fuga", "", "| Verificación | Resultado | Cifras |", "| --- | --- | --- |"]
    for k, v in res.items():
        if k in ("contrato_datos", "resumen"):
            continue
        cifras = {a: b for a, b in v.items() if a not in ("ok", "criterio", "nota")}
        L.append(f"| {k} | {'aprueba' if v['ok'] else 'NO aprueba'} | `{json.dumps(cifras, ensure_ascii=False)}` |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    out = RAIZ / "auditoria" / "resultados"
    out.mkdir(parents=True, exist_ok=True)
    r = ejecutar(a.rapido)
    (out / "auditoria_fuga.json").write_text(json.dumps(r, indent=2, ensure_ascii=False, default=str))
    (out / "auditoria_fuga.md").write_text(a_markdown(r))
    print(json.dumps(r["resumen"], indent=2))
