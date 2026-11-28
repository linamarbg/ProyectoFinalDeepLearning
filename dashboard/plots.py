"""Figuras del dashboard. Cada función recibe datos ya cargados y devuelve una figura de Plotly.

Paleta: los ocho tonos categóricos de la paleta de referencia, en orden fijo, sobre una superficie
clara. Un modelo resaltado usa el azul y el resto, gris. Las interrupciones usan el rojo y siempre
llevan su etiqueta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SUPERFICIE = "#fcfcfb"
TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
REJILLA = "#e6e5e0"
GRIS = "#b4b2a9"
AZUL, NARANJA, AGUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
FUENTE = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"


def _base(fig: go.Figure, titulo: str = "", alto: int = 360) -> go.Figure:
    fig.update_layout(
        title={"text": titulo, "x": 0, "font": {"size": 15, "color": TEXTO}}, height=alto,
        paper_bgcolor=SUPERFICIE, plot_bgcolor=SUPERFICIE, font={"family": FUENTE, "color": TEXTO_2, "size": 12},
        margin={"l": 56, "r": 16, "t": 48 if titulo else 16, "b": 44}, hoverlabel={"font_family": FUENTE},
        legend={"orientation": "h", "y": -0.18, "x": 0},
    )
    fig.update_xaxes(showgrid=False, linecolor=REJILLA, ticks="outside", tickcolor=REJILLA)
    fig.update_yaxes(gridcolor=REJILLA, zeroline=False, linecolor=REJILLA)
    return fig


def vacia(mensaje: str) -> go.Figure:
    fig = _base(go.Figure(), alto=220)
    fig.add_annotation(text=mensaje, showarrow=False, font={"size": 13, "color": TEXTO_2},
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False), fig.update_yaxes(visible=False)
    return fig


# --- EDA ------------------------------------------------------------------------------------------

def anual(filas: list[dict]) -> go.Figure:
    t = pd.DataFrame(filas)
    fig = go.Figure(go.Bar(x=t["anio_t1"], y=100 * t["interrupcion"], marker_color=ROJO,
                           marker_line_width=0, hovertemplate="%{x}: %{y:.1f} % de semanas con interrupción<extra></extra>",
                           text=[f"{v:.1f} %" for v in 100 * t["interrupcion"]], textposition="outside"))
    fig.update_yaxes(title="% de filas con interrupción", rangemode="tozero")
    return _base(fig, "Semanas de interrupción por año (razón < 0,5)")


def mercados(filas: list[dict], n: int = 12) -> go.Figure:
    t = pd.DataFrame(filas).sort_values("filas", ascending=False).head(n).iloc[::-1]
    fig = go.Figure(go.Bar(y=t["mercado"], x=t["filas"], orientation="h", marker_color=AZUL, marker_line_width=0,
                           customdata=np.c_[t["corredores"], 100 * t["frac_filas"]],
                           hovertemplate="%{y}<br>%{x:,} filas · %{customdata[0]} corredores · "
                                         "%{customdata[1]:.1f} % del panel<extra></extra>"))
    fig.update_xaxes(title="filas del panel")
    return _base(fig, f"Los {n} mercados con más filas", alto=420)


def acf(valores: list[float], max_rezago: int = 26) -> go.Figure:
    v = np.asarray(valores[1:max_rezago + 1])
    fig = go.Figure(go.Bar(x=np.arange(1, len(v) + 1), y=v, marker_color=[AZUL if x >= 0 else NARANJA for x in v],
                           marker_line_width=0, hovertemplate="rezago %{x}: %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="rezago (semanas)"), fig.update_yaxes(title="autocorrelación")
    return _base(fig, "Autocorrelación de la serie nacional de y_reg")


def ventana(filas: list[dict]) -> go.Figure:
    t = pd.DataFrame(filas)
    fig = go.Figure(go.Scatter(x=t["L"], y=t["mae_eval"], mode="lines+markers", line={"color": AZUL, "width": 2},
                               marker={"size": 8}, hovertemplate="L = %{x}: MAE %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title="semanas de historia (L)", type="log"), fig.update_yaxes(title="MAE")
    return _base(fig, "MAE según las semanas de historia")


# --- Modelos --------------------------------------------------------------------------------------

def lideres(t: pd.DataFrame, nombre, resaltado: str | None = None) -> go.Figure:
    t = t.sort_values("mae_media", ascending=False)
    colores = [AZUL if m == resaltado else GRIS for m in t["modelo"]]
    fig = go.Figure(go.Bar(
        y=[nombre(m) for m in t["modelo"]], x=t["mae_media"], orientation="h", marker_color=colores,
        marker_line_width=0, error_x={"type": "data", "array": t["mae_de"].fillna(0), "color": TEXTO_2, "thickness": 1},
        customdata=t[["semillas"]], hovertemplate="%{y}: MAE %{x:.4f} (%{customdata[0]} semillas)<extra></extra>"))
    lo = float(t["mae_media"].min())
    fig.update_xaxes(title="MAE de y_reg en 2025 (media ± DE entre semillas)", range=[lo * 0.97, t["mae_media"].max() * 1.01])
    return _base(fig, alto=560)


def diferencias(t: pd.DataFrame, nombre, delta: float = 0.0032) -> go.Figure:
    t = t.sort_values("dif_media")
    fig = go.Figure()
    fig.add_vrect(x0=-delta, x1=delta, fillcolor=REJILLA, opacity=0.5, line_width=0)
    fig.add_vline(x=0, line_color=TEXTO_2, line_width=1)
    fig.add_trace(go.Scatter(
        x=t["dif_media"], y=[nombre(m) for m in t["modelo"]], mode="markers", marker={"size": 9, "color": AZUL},
        error_x={"type": "data", "symmetric": False, "array": t["ic_sup"] - t["dif_media"],
                 "arrayminus": t["dif_media"] - t["ic_inf"], "color": AZUL, "thickness": 2},
        customdata=np.c_[t["ic_inf"], t["ic_sup"], t["decision"]],
        hovertemplate="%{y}: %{x:+.5f} [%{customdata[0]:+.5f}, %{customdata[1]:+.5f}]<br>%{customdata[2]}<extra></extra>"))
    fig.add_annotation(x=0, y=1.04, yref="paper", text="banda gris: ±δ (equivalencia práctica)", showarrow=False,
                       font={"size": 11, "color": TEXTO_2})
    fig.update_xaxes(title="MAE del modelo − MAE de la CNN (negativo: mejor que la CNN)")
    return _base(fig, alto=440)


def serie_prediccion(hist: pd.DataFrame, pred: pd.DataFrame, nombre_modelo: str) -> go.Figure:
    """Historia observada y pronóstico de 2025 con su intervalo conformal, en la escala de la razón."""
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=0.5, fillcolor=ROJO, opacity=0.06, line_width=0)
    fig.add_annotation(x=0, xref="paper", y=0.25, text="zona de interrupción (razón < 0,5)", showarrow=False,
                       xanchor="left", font={"size": 11, "color": ROJO})
    fig.add_trace(go.Scatter(x=hist["semana_t1"], y=np.expm1(hist["y_reg"]), mode="lines", name="Observado",
                             line={"color": TEXTO_2, "width": 2},
                             hovertemplate="%{x|%Y-%m-%d}: razón observada %{y:.2f}<extra></extra>"))
    con = pred.dropna(subset=["inf"])
    if len(con):
        fig.add_trace(go.Scatter(x=np.r_[con["semana_t1"], con["semana_t1"][::-1]],
                                 y=np.r_[con["sup"], con["inf"][::-1]], fill="toself", fillcolor="rgba(42,120,214,0.15)",
                                 line={"width": 0}, hoverinfo="skip", name="Intervalo conformal 90 %"))
    fig.add_trace(go.Scatter(x=pred["semana_t1"], y=pred["razon"], mode="lines+markers", name=f"Pronóstico: {nombre_modelo}",
                             line={"color": AZUL, "width": 2}, marker={"size": 6},
                             hovertemplate="%{x|%Y-%m-%d}: pronóstico %{y:.2f}<extra></extra>"))
    fig.update_yaxes(title="razón t+1 / promedio de 8 semanas", rangemode="tozero")
    return _base(fig, alto=400)


def aportes(lista: list[tuple[str, float]], n: int = 10) -> go.Figure:
    top = lista[:n][::-1]
    fig = go.Figure(go.Bar(y=[a for a, _ in top], x=[v for _, v in top], orientation="h", marker_line_width=0,
                           marker_color=[AZUL if v >= 0 else NARANJA for _, v in top],
                           hovertemplate="%{y}: %{x:+.4f} en y_reg<extra></extra>"))
    fig.add_vline(x=0, line_color=TEXTO_2, line_width=1)
    fig.update_xaxes(title="aporte al pronóstico (azul sube, naranja baja)")
    return _base(fig, alto=380)


def cobertura(t: pd.DataFrame, nombre) -> go.Figure:
    m = t[(t["tipo"] == "marginal")]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.45, 1], y=[0.45, 1], mode="lines", line={"color": GRIS, "dash": "dot", "width": 1},
                             hoverinfo="skip", showlegend=False))
    for color, (modelo, g) in zip([AZUL, NARANJA, AGUA], m.groupby("modelo")):
        g = g.sort_values("nominal")
        fig.add_trace(go.Scatter(x=g["nominal"], y=g["cobertura"], mode="lines+markers", name=nombre(modelo),
                                 line={"color": color, "width": 2}, marker={"size": 8},
                                 hovertemplate=f"{nombre(modelo)}: nominal %{{x:.0%}} → real %{{y:.1%}}<extra></extra>"))
    fig.update_xaxes(title="cobertura nominal", tickformat=".0%"), fig.update_yaxes(title="cobertura en 2025", tickformat=".0%")
    return _base(fig, "Calibración de los intervalos conformales", alto=380)


def pareto(t: pd.DataFrame, nombre) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=t["ms_lote_1_mediana"], y=t["mae_2025_exportado"], mode="markers+text", text=[nombre(m) for m in t["modelo"]],
        textposition="top center", textfont={"size": 10, "color": TEXTO_2}, marker={"size": 10, "color": AZUL},
        customdata=np.c_[t["parametros"], t["mflops_por_observacion"], t["memoria_pico_mb_lote_512"]],
        hovertemplate="%{text}<br>MAE %{y:.4f} · %{x:.2f} ms por muestra<br>%{customdata[0]:,} parámetros · "
                      "%{customdata[1]:.1f} MFLOPs · %{customdata[2]:.0f} MB<extra></extra>"))
    fig.update_xaxes(title="latencia por muestra en CPU, un hilo (ms, escala log)", type="log")
    fig.update_yaxes(title="MAE en 2025 (semilla 1)")
    return _base(fig, "Error frente a costo de inferencia", alto=420)
