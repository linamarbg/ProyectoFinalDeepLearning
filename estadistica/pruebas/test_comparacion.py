"""Pruebas del módulo estadistica/comparacion.py contra referencias conocidas.

Ejecutar:  python -m pytest estadistica/pruebas -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comparacion as K  # noqa: E402

RNG = np.random.default_rng(0)


def test_dm_hln_h1_es_t_de_una_muestra():
    # Con h = 1 y sin rezagos extra, DM·factor HLN = t de una muestra sobre d (gl = T − 1)
    l1, l2 = RNG.gamma(2, 1, 52), RNG.gamma(2, 1, 52)
    r = K.diebold_mariano_hln(l1, l2)
    t = stats.ttest_1samp(l1 - l2, 0)
    assert np.isclose(r["dm_hln"], t.statistic) and np.isclose(r["p"], t.pvalue)


def test_dm_hln_factor_h2():
    # Factor de Harvey, Leybourne y Newbold (1997) con h = 2
    d = RNG.normal(0.1, 1, 40)
    r = K.diebold_mariano_hln(d, np.zeros(40), h=2)
    T = 40
    dc = d - d.mean()
    var = (dc @ dc) / T + 2 * (dc[1:] @ dc[:-1]) / T
    dm = d.mean() / np.sqrt(var / T)
    assert np.isclose(r["dm"], dm)
    assert np.isclose(r["dm_hln"], dm * np.sqrt((T + 1 - 4 + 2 / T) / T))


def test_dm_unilateral_detecta_mejor_modelo():
    l2 = RNG.gamma(2, 1, 200)
    l1 = l2 - 0.3 + RNG.normal(0, 0.2, 200)
    assert K.diebold_mariano_hln(l1, l2, alternativa="menor")["p"] < 1e-6
    assert K.diebold_mariano_hln(l1, l2, alternativa="mayor")["p"] > 0.99


def test_holm_coincide_con_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(K.holm(p)["p_holm"], multipletests(p, method="holm")[1])


def test_friedman_y_diferencia_critica_de_demsar():
    tabla = pd.DataFrame(RNG.normal(size=(10, 3)), columns=list("abc"))
    r = K.friedman_nemenyi(tabla)
    assert np.isclose(r["p"], stats.friedmanchisquare(*[tabla[c] for c in tabla]).pvalue)
    # q_0,05 para k = 3 en Demšar (2006, tabla 5a) = 2,343
    assert np.isclose(r["diferencia_critica"], 2.343 * np.sqrt(3 * 4 / (6 * 10)), atol=1e-3)


def test_nemenyi_detecta_orden_perfecto():
    tabla = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0) + 1, "c": np.arange(20.0) + 2})
    r = K.friedman_nemenyi(tabla)
    sig = {(x["a"], x["b"]): x["significativo"] for x in r["pares"]}
    assert sig[("a", "c")] and r["kendall_W"] == pytest.approx(1.0)


def test_tamanos_de_efecto():
    assert K.cliff_delta(np.array([3, 4, 5]), np.array([0, 1, 2])) == 1.0
    assert K.cliff_delta(np.array([1, 2]), np.array([1, 2])) == 0.0
    assert K.rango_biserial_pareado(np.array([-1.0, -2, -3, -4])) == -1.0
    d = np.array([0.5, 1.0, 1.5])
    assert np.isclose(K.cohen_dz(d), 1.0 / 0.5)
    assert K.prob_superioridad(np.array([-1, -1, 1, 0])) == 0.625


def test_wilcoxon_minimo_con_cinco_corridas():
    # Sección 7 del enunciado: con n = 5 el p exacto bilateral mínimo es 2/32 = 0,0625
    a = np.array([1.0, 1.1, 1.2, 1.3, 1.4])
    r = K.comparar_pareado(a, a + np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    assert np.isclose(r["wilcoxon_p"], 0.0625) and np.isclose(r["wilcoxon_p_minimo_posible"], 0.0625)


def test_tost_y_mde():
    d = np.array([0.001, -0.002, 0.0005, 0.0015, -0.001, 0.0])
    assert K.tost_pareado(d, 0.01)["equivalente"]
    assert not K.tost_pareado(d + 0.02, 0.01)["equivalente"]
    from statsmodels.stats.power import TTestPower
    mde = K.diferencia_minima_detectable(0.004, 6)
    assert np.isclose(TTestPower().power(effect_size=mde / 0.004, nobs=6, alpha=0.05), 0.8, atol=1e-4)
    assert K.corridas_necesarias(0.004, 0.01) >= 2


def test_rope_suma_uno_y_nadeau_bengio():
    d = RNG.normal(0.002, 0.003, 8)
    r = K.rope_bayesiano(d, 0.005)
    assert np.isclose(r["p_izq"] + r["p_rope"] + r["p_der"], 1)
    nb = K.t_nadeau_bengio(d, n_ajuste=500_000, n_eval=100_000)
    assert abs(nb["t"]) < abs(stats.ttest_1samp(d, 0).statistic)


def test_bootstrap_bloques_cubre_media():
    x = RNG.normal(1.0, 1.0, 400)
    lo, hi = K.bootstrap_bloques(x, B=2000)
    assert lo < 1.0 < hi and hi - lo < 0.5


def test_ljung_box_y_bds():
    ruido = RNG.normal(size=300)
    ar = np.zeros(300)
    for t in range(1, 300):
        ar[t] = 0.7 * ar[t - 1] + ruido[t]
    assert K.ljung_box(ruido, rezagos=(4,))["p"].iloc[0] > 0.01
    assert K.ljung_box(ar, rezagos=(4,))["p"].iloc[0] < 1e-6
    assert (K.bds_residuos(ar)["p"] < 0.01).all()


def _predicciones_sinteticas():
    semanas = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    filas = np.arange(30 * 50)
    y = RNG.gamma(2, 0.3, len(filas))
    sem = np.repeat(semanas, 50)
    partes = []
    for m, ruido in [("mlp", 0.30), ("lstm", 0.25), ("cnn1d", 0.28)]:
        for s in range(6):
            yhat = y + np.random.default_rng(s).normal(0, ruido, len(y))
            partes.append(pd.DataFrame({"fila": filas, "semana_t1": sem, "y_real": y, "y_pred": yhat,
                                        "modelo": m, "semilla": s}))
    return pd.concat(partes, ignore_index=True)


def test_flujo_completo_sintetico():
    df = _predicciones_sinteticas()
    K.validar(df)
    met = K.metricas_por_corrida(df, escala=0.5)
    tabla = K.tabla_comparativa(met)
    assert tabla["modelo"].iloc[0] == "lstm"
    base = K.definir_baseline(tabla, met, delta=0.01)
    assert base.modelo == "lstm" and np.isfinite(base.mde_entre_semillas)
    comp = K.comparaciones_pareadas(met, K.perdida_semanal(df), ["mlp", "lstm", "cnn1d"], delta=0.01)
    assert {"dm_p_holm", "semillas_t_p_holm"} <= set(comp.columns)
    fr = K.friedman_nemenyi(met.pivot(index="semilla", columns="modelo", values="mae"))
    assert fr["rangos_medios"]["lstm"] == 1.0


def test_validar_rechaza_filas_distintas():
    df = _predicciones_sinteticas()
    malo = df[~((df["modelo"] == "mlp") & (df["semilla"] == 0) & (df["fila"] == 0))]
    with pytest.raises(ValueError):
        K.validar(malo)


def test_potencia_coincide_con_statsmodels_y_no_es_nan_con_efectos_grandes():
    """Con efectos moderados coincide con statsmodels; con efectos grandes, donde statsmodels 0.15
    devuelve NaN (corrida definitiva, δ/σ_d ≈ 4,3 y 4,6 con n = 8), da una potencia finita ≈ 1."""
    from statsmodels.stats.power import TTestPower
    for efecto in (0.5, 1.0, 2.0, 3.0):
        esperado = TTestPower().power(effect_size=efecto, nobs=8, alpha=0.05, alternative="two-sided")
        assert K.potencia_t_pareada(1.0, 8, efecto) == pytest.approx(esperado, abs=1e-10)
    for efecto in (4.0, 4.272, 4.638, 10.0):
        p = K.potencia_t_pareada(1.0, 8, efecto)
        assert np.isfinite(p) and 0.9999 <= p <= 1.0
    # monótona en el efecto, salvo el ruido de 1e-9 de la cola de scipy cuando la potencia ya es ≈ 1
    ps = [K.potencia_t_pareada(1.0, 8, e) for e in np.linspace(0.1, 8, 40)]
    assert all(b >= a - 1e-6 for a, b in zip(ps, ps[1:]))
