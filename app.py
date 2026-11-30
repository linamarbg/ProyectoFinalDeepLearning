"""Dashboard del proyecto: pronóstico del abastecimiento semanal de corredores de alimentos (SIPSA-A).

Local:   python app.py                       (http://127.0.0.1:8050)
Render:  gunicorn app:server                  (ver render.yaml)

La app solo carga artefactos ya entrenados (ONNX) y resultados precalculados; nunca entrena ni importa
el código de `src/`. Ver dashboard/ para la lógica de datos, inferencia, explicación y figuras.
"""
from __future__ import annotations

import dash
from dash import Dash, dcc, html

app = Dash(__name__, use_pages=True, title="Abastecimiento SIPSA-A", suppress_callback_exceptions=True)
server = app.server

ENLACES = [("Contexto", "/"), ("Datos", "/eda"), ("Modelos", "/modelos")]

app.layout = html.Div(className="pagina", children=[
    html.Header(className="cabecera", children=[
        html.Div(className="marca", children=[
            html.Img(src=app.get_asset_url("img/logo.svg"), className="marca-logo", alt=""),
            html.Span("SIPSA-A", className="marca-sigla"),
            html.Span("Pronóstico del abastecimiento de alimentos", className="marca-texto")]),
        html.Nav(className="nav", children=[dcc.Link(t, href=h, className="nav-enlace") for t, h in ENLACES]),
    ]),
    html.Main(dash.page_container, className="contenido"),
    html.Footer(className="pie", children=[
        html.Img(src=app.get_asset_url("img/productos.svg"), className="pie-productos", alt=""),
        "Lina Margarita Buelvas y Camilo Molina Guerrero · Proyecto final de Deep Learning, 2026 · "
        "Datos: DANE, SIPSA-A (catálogo de microdatos 697)."]),
])

if __name__ == "__main__":
    app.run(debug=False)
