"""Sección 2: exploración de los datos, con filtros. Todo sale de eda/resultados/ y de la muestra."""
from __future__ import annotations

import dash
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from dashboard import data, plots

dash.register_page(__name__, path="/eda", name="Datos", title="Datos · Abastecimiento SIPSA-A")


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def _calidad() -> html.Div:
    g = data.general()
    if g is None:
        return html.Div("Pendiente: eda/resultados/general_resultados.json no está.", className="nota")
    reglas = g["reglas"]
    violadas = sum(v for v in reglas.values())
    falt = g["faltantes"]
    filas = [html.Tr([html.Td(f["columna"]), html.Td(_pct(f["fraccion"]))]) for f in falt]
    desp = g["desplazamiento"]["entrenamiento_inicio_vs_ultimas52"]["psi"]
    top = sorted(desp.items(), key=lambda kv: -kv[1])[:3]
    return html.Div(className="rejilla", children=[
        html.Div(className="tarjeta", children=[
            html.H3("Calidad"),
            html.P(f"{len(reglas)} reglas de consistencia, {violadas} violaciones. "
                   f"{g['duplicados']['clave_repetida']} claves repetidas y {g['duplicados']['fila_repetida']} filas "
                   "duplicadas."),
            html.Div("Fuente: eda/resultados/general_resultados.json", className="fuente")]),
        html.Div(className="tarjeta", children=[
            html.H3("Faltantes informativos"),
            html.Table(className="tabla", children=[html.Thead(html.Tr([html.Th("Variable"), html.Th("Faltan")])),
                                                    html.Tbody(filas)]),
            html.Div("Se imputan con la mediana del entrenamiento y llevan un indicador de ausencia.", className="fuente")]),
        html.Div(className="tarjeta", children=[
            html.H3("Cambio de distribución"),
            html.P("Las variables que más cambian entre el inicio del entrenamiento y sus últimas 52 semanas (PSI): "
                   + ", ".join(f"{k} ({v:.2f})".replace(".", ",") for k, v in top) + ". Por eso la validación es "
                   "de origen móvil y antig_sem no entra a los modelos."),
            html.Div("Un PSI mayor que 0,25 suele leerse como cambio fuerte.", className="fuente")]),
    ])


def layout():
    g, s, m = data.general(), data.series(), data.muestra()
    opciones = []
    if m is not None:
        meta, _ = m
        corr = meta.drop_duplicates(["mercado", "cod_mpio"]).sort_values("etiqueta")
        opciones = [{"label": r.etiqueta, "value": f"{r.mercado}|{r.cod_mpio}"} for r in corr.itertuples()]
    return html.Div([
        html.Div(className="encabezado", children=[
            html.Div(children=[
                html.Div("Sección 2 · Análisis exploratorio", className="sobretitulo"),
                html.H1("Los datos"),
                html.P(className="entradilla", children=(
                    "Cómo se comporta el abastecimiento semanal: cuántas semanas son de interrupción, dónde se "
                    "concentran los datos, cuánta memoria tiene la serie y qué tan limpia es.")),
            ]),
            html.Img(src=dash.get_asset_url("img/banner_eda.svg"),
                     alt="Ilustración: una lupa revisa barras y una serie semanal sobre surcos de cultivo"),
        ]),
        html.H2("Objetivo y balance"),
        html.Div(className="rejilla-2", children=[
            html.Div(className="tarjeta", children=[dcc.Graph(figure=plots.anual(g["temporal"]["anual"]) if g else
                                                              plots.vacia("Pendiente"), config={"displayModeBar": False})]),
            html.Div(className="tarjeta", children=[
                html.H3("Distribución del objetivo en el entrenamiento"),
                html.P(f"Media {g['objetivo']['media']:.3f}, mediana {g['objetivo']['mediana']:.3f}. "
                       f"{_pct(g['objetivo']['frac_cero'])} de las filas tienen y = 0 (nada de abastecimiento en t+1) "
                       f"y {_pct(g['objetivo']['prevalencia_interrupcion'])} son interrupciones."
                       .replace(".", ",", 2) if g else "Pendiente"),
                html.P("La clase de interrupción es minoritaria pero frecuente, alrededor de una semana de cada "
                       "cuatro. Por eso el AUC de interrupción acompaña al MAE.", className="nota")]),
        ]),
        html.H2("Dónde están los datos"),
        html.Div(className="tarjeta", children=[
            html.Div(className="controles", children=[html.Div(className="control", children=[
                html.Label("Número de mercados"), dcc.Slider(id="eda-n", min=5, max=30, step=1, value=12,
                                                             marks={5: "5", 15: "15", 30: "30"})])]),
            dcc.Graph(id="eda-mercados", config={"displayModeBar": False})]),
        html.H2("Memoria de la serie"),
        html.Div(className="rejilla-2", children=[
            html.Div(className="tarjeta", children=[dcc.Graph(
                figure=plots.acf(s["dependencia"]["acf_nacional"]) if s else plots.vacia("Pendiente"),
                config={"displayModeBar": False})]),
            html.Div(className="tarjeta", children=[dcc.Graph(
                figure=plots.ventana(s["ventana"]["tabla"]) if s else plots.vacia("Pendiente"),
                config={"displayModeBar": False})]),
        ]),
        html.H2("Explorador de corredores"),
        html.Div(className="tarjeta", children=[
            html.Div(className="controles", children=[html.Div(className="control", children=[
                html.Label("Corredor (muestra de 24 rutas de los 6 mercados más grandes)"),
                dcc.Dropdown(id="eda-corredor", options=opciones, value=opciones[0]["value"] if opciones else None,
                             clearable=False)])]),
            dcc.Graph(id="eda-serie", config={"displayModeBar": False}),
            html.Div("Razón entre el abastecimiento de la semana y su promedio de las 8 previas; los puntos rojos son "
                     "semanas de interrupción.", className="fuente")]),
        html.H2("Calidad y cambio de distribución"),
        _calidad(),
    ])


@callback(Output("eda-mercados", "figure"), Input("eda-n", "value"))
def _mercados(n):
    g = data.general()
    return plots.mercados(g["representacion"]["mercados"], n) if g else plots.vacia("Pendiente")


@callback(Output("eda-serie", "figure"), Input("eda-corredor", "value"))
def _serie(valor):
    h = data.historia()
    if h is None or not valor:
        return plots.vacia("Pendiente: falta data/dashboard/series_muestra.csv")
    mercado, cod = valor.split("|")
    t = h[(h["mercado"] == mercado) & (h["cod_mpio"] == cod)].sort_values("semana_t1")
    r = np.expm1(t["y_reg"])
    interr = r < 0.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["semana_t1"], y=r, mode="lines", line={"color": plots.TEXTO_2, "width": 2},
                             name="Razón", hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["semana_t1"][interr], y=r[interr], mode="markers", name="Interrupción",
                             marker={"color": plots.ROJO, "size": 8}, hovertemplate="%{x}: %{y:.2f} (interrupción)<extra></extra>"))
    fig.add_hline(y=0.5, line_dash="dot", line_color=plots.ROJO, line_width=1)
    fig.update_yaxes(title="razón", rangemode="tozero")
    return plots._base(fig, alto=360)
