"""Sección 3: modelos. Tabla de líderes, predicción en vivo con incertidumbre y explicación, calibración,
diferencias frente a la CNN, costo y el modelo original."""
from __future__ import annotations

import dash
import numpy as np
import pandas as pd
from dash import Input, Output, callback, dcc, html

from dashboard import data, explain, inference, plots

dash.register_page(__name__, path="/modelos", name="Modelos", title="Modelos · Abastecimiento SIPSA-A")

MODELOS = ["original", "tft", "transformer", "cnn", "mlp", "patchtst", "rnn", "lstm", "gru", "mlp_e2", "dlinear",
           "nbeats", "tcn", "nhits", "itransformer", "lineal"]


def _tabla_lideres() -> html.Div:
    t, fuente = data.tabla_modelos()
    if t is None:
        return html.Div("Pendiente: no hay tabla de 2025 en esta rama.", className="nota")
    filas = []
    for i, r in enumerate(t.sort_values("mae_media").itertuples(), 1):
        de = "" if pd.isna(r.mae_de) else f" ± {r.mae_de:.4f}"
        tipo = "referencia" if r.modelo in data.REFERENCIAS else ("original" if r.modelo == "original" else "red")
        vivo = "en vivo" if inference.disponible(r.modelo) else "precalculado"
        filas.append(html.Tr([html.Td(i), html.Td(data.nombre(r.modelo)), html.Td(tipo), html.Td(int(r.semillas)),
                              html.Td(f"{r.mae_media:.4f}{de}"), html.Td(f"{r.auc:.3f}"), html.Td(vivo)]))
    return html.Div([
        html.Table(className="tabla", children=[
            html.Thead(html.Tr([html.Th(c) for c in ["#", "Modelo", "Tipo", "Semillas", "MAE (media ± DE)",
                                                     "AUC interrupción", "Inferencia"]])),
            html.Tbody(filas)]),
        html.Div(f"Fuente: {fuente}. MAE de y_reg en 2025; menor es mejor.", className="fuente")])


def _estado_original() -> str:
    import json
    g = data.RAIZ / "estadistica" / "resultados_e3" / "global.json"
    if not g.exists():
        return "La corrida definitiva en 2025, sus pruebas y su artefacto aparecen aquí cuando existan."
    v = json.loads(g.read_text())
    mcs = ", ".join(data.nombre(m) for m in v.get("mcs", {}).get("conjunto", []))
    ver = v["veredicto"]
    return (f"Regla R3 en 2025 ({v.get('semillas', 10) if isinstance(v.get('semillas'), int) else len(v.get('semillas', [])) or 10} semillas): "
            f"supera a {ver['contrastes_superados']} de {ver['contrastes']} rivales por más de δ; "
            f"R3 {'se verifica' if ver['r3_principal'] else 'no se verifica'}. Model Confidence Set: {{{mcs}}}." + _detalle())


def _detalle() -> str:
    import pandas as pd
    f = data.RAIZ / "estadistica" / "resultados_e3" / "familia_principal.csv"
    if not f.exists():
        return ""
    t = pd.read_csv(f)
    redes = t[t["rival"] != "lineal"]
    menor = redes[redes["dif_media_semillas"] < 0]
    sig = menor[menor["p_max_holm"] < 0.05]
    eq = redes[redes["equivalente_tost"]]
    return (f" Tiene menor MAE que {len(menor)} de las {len(redes)} redes; la diferencia es significativa en "
            f"{len(sig)}, pero menor que δ: el TOST declara equivalencia práctica con {len(eq)}.")


def layout():
    m = data.muestra()
    opciones_corr, semanas = [], []
    if m is not None:
        meta, _ = m
        corr = meta.drop_duplicates(["mercado", "cod_mpio"]).sort_values("etiqueta")
        opciones_corr = [{"label": r.etiqueta, "value": f"{r.mercado}|{r.cod_mpio}"} for r in corr.itertuples()]
    modelos = [{"label": data.nombre(x) + ("" if inference.disponible(x) else " (sin artefacto)"), "value": x,
                "disabled": not inference.disponible(x)} for x in MODELOS]
    inicial = next((x["value"] for x in modelos if not x["disabled"]), None)
    c, k, cob = data.contrastes_cnn(), data.costo(), data.cobertura_conforme()
    return html.Div([
        html.Div(className="encabezado", children=[
            html.Div(children=[
                html.Div("Sección 3 · Modelos", className="sobretitulo"),
                html.H1("Los modelos"),
                html.P(className="entradilla", children=(
                    "Los 15 modelos de la comparación, el modelo original y las referencias simples, evaluados una sola "
                    "vez en 2025. Puedes pedirle a cualquiera un pronóstico para una ruta y una semana, ver cuán seguro "
                    "está y por qué pronostica lo que pronostica.")),
            ]),
            html.Img(src=dash.get_asset_url("img/banner_modelos.svg"),
                     alt="Ilustración: la ventana de 52 semanas pasa por la CNN causal; una compuerta mezcla un experto "
                         "de interrupción y uno de semana normal"),
        ]),
        html.H2("Tabla de líderes"),
        html.Div(className="tarjeta", children=[_tabla_lideres()]),
        html.H2("Predicción en vivo"),
        html.Div(className="tarjeta", children=[
            html.Div(className="controles", children=[
                html.Div(className="control", children=[html.Label("Modelo"), dcc.Dropdown(
                    id="mod-modelo", options=modelos, value=inicial, clearable=False)]),
                html.Div(className="control", children=[html.Label("Ruta (municipio → central)"), dcc.Dropdown(
                    id="mod-corredor", options=opciones_corr, value=opciones_corr[0]["value"] if opciones_corr else None,
                    clearable=False)]),
                html.Div(className="control", children=[html.Label("Semana objetivo de 2025"), dcc.Dropdown(
                    id="mod-semana", clearable=False)]),
            ]),
            html.Div(id="mod-resumen"),
            dcc.Graph(id="mod-serie", config={"displayModeBar": False}),
            html.Div("El intervalo conformal al 90 % de cada semana usa solo los errores de las semanas anteriores de "
                     "2025 del mismo modelo; las 8 primeras semanas no tienen intervalo.", className="fuente"),
        ]),
        html.H2("Por qué pronostica eso"),
        html.Div(className="tarjeta", children=[
            dcc.Graph(id="mod-aportes", config={"displayModeBar": False}),
            html.Div("Explicación por oclusión: cuánto cambia el pronóstico de la semana elegida al quitar cada grupo de "
                     "entradas (una covariable pasa a su media del entrenamiento; un tramo de la historia, a «sin dato»). "
                     "No es aditiva: los grupos interactúan.", className="fuente")]),
        html.H2("Incertidumbre y calibración"),
        html.Div(className="rejilla-2", children=[
            html.Div(className="tarjeta", children=[dcc.Graph(
                figure=plots.cobertura(cob, data.nombre) if cob is not None else plots.vacia("Pendiente"),
                config={"displayModeBar": False}),
                html.Div("Fuente: resultados/exploratorios_e2/conforme_resumen.csv (los tres modelos de menor MAE).",
                         className="fuente")]),
            html.Div(className="tarjeta", children=[
                html.H3("Lo que el modelo no sabe"),
                html.P("Los intervalos al 90 % cubren el 90 % de las semanas, pero son anchos: alrededor de ±0,64 en y_reg. "
                       "Para una ruta concreta, el modelo distingue bien una semana normal de una caída fuerte, pero no "
                       "puede precisar el volumen exacto."),
                html.P("El error es mayor en las semanas de interrupción y en las rutas con menos de un año de historia "
                       "(resultados/exploratorios_e2/segmentos.csv).", className="nota")]),
        ]),
        html.H2("¿Hay diferencias reales entre modelos?"),
        html.Div(className="tarjeta", children=[dcc.Graph(
            figure=plots.diferencias(c, data.nombre) if c is not None else plots.vacia("Pendiente"),
            config={"displayModeBar": False}),
            html.Div("Diferencia de MAE frente a la CNN del E1 con IC 95 % por bloques de semanas. Casi todas las "
                     "diferencias caen dentro de ±δ: los mejores modelos son prácticamente equivalentes.",
                     className="fuente")]),
        html.H2("Costo"),
        html.Div(className="tarjeta", children=[dcc.Graph(
            figure=plots.pareto(k, data.nombre) if k is not None else plots.vacia("Pendiente: falta resultados/costo_inferencia.csv"),
            config={"displayModeBar": False}),
            html.Div("Medido en las mismas condiciones para todos: CPU, un hilo de ONNX Runtime.", className="fuente")]),
        html.H2("El modelo original"),
        html.Div(className="rejilla-2", children=[
            html.Div(className="tarjeta", children=[
                html.H3("Idea"),
                html.P("Una CNN que separa los dos regímenes del problema. Una compuerta estima la probabilidad de que "
                       "la próxima semana sea de interrupción, y dos expertos pronostican cada régimen; el pronóstico "
                       "es su mezcla. La compuerta se entrena también con el régimen observado."),
                html.P("Procedencia: la mezcla de expertos de Jacobs, Jordan, Nowlan y Hinton (1991), reimplementada desde "
                       "su formulación y modificada con la supervisión del régimen.", className="nota"),
                html.Pre(className="codigo", children=(
                    "z  = [CNN(ventana), covariables, embeddings]\n"
                    "g  = σ(uᵀz + c)            # P(interrupción)\n"
                    "ŷ  = g·h_int(z) + (1−g)·h_norm(z)\n"
                    "L  = MAE(ŷ, y) + λ·BCE(g, 1[y < ln 1,5])")),
            ]),
            html.Div(className="tarjeta", children=[
                html.H3("Estado"),
                html.P(_estado_original()),
                html.P("Garantía teórica: una cota de Lipschitz demostrada para toda la red (experiments/lipschitz.md), "
                       "verificada numéricamente en las pruebas.", className="nota")]),
        ]),
    ])


@callback(Output("mod-semana", "options"), Output("mod-semana", "value"), Input("mod-corredor", "value"))
def _semanas(corredor):
    m = data.muestra()
    if m is None or not corredor:
        return [], None
    meta, _ = m
    mercado, cod = corredor.split("|")
    s = sorted(meta[(meta["mercado"] == mercado) & (meta["cod_mpio"] == cod)]["semana_t1"].unique())
    return [{"label": x, "value": x} for x in s], s[len(s) // 2] if s else None


def _filas(corredor: str):
    meta, arr = data.muestra()
    mercado, cod = corredor.split("|")
    idx = np.flatnonzero((meta["mercado"] == mercado).to_numpy() & (meta["cod_mpio"] == cod).to_numpy())
    return meta.iloc[idx].reset_index(drop=True), {k: v[idx] for k, v in arr.items()}


@callback(Output("mod-serie", "figure"), Output("mod-resumen", "children"), Output("mod-aportes", "figure"),
          Input("mod-modelo", "value"), Input("mod-corredor", "value"), Input("mod-semana", "value"))
def _predecir(modelo, corredor, semana):
    if not (modelo and corredor and semana) or data.muestra() is None:
        v = plots.vacia("Elige un modelo, una ruta y una semana.")
        return v, None, v
    meta, arr = _filas(corredor)
    y = inference.predecir(modelo, arr["x"], arr["covariables"], arr["categoricas"])
    pred = pd.DataFrame({"semana_t1": meta["semana_t1"], "y": y, "razon": inference.razon(y)})
    iv = data.intervalos()
    q = (iv[iv["modelo"] == modelo].set_index("semana_t1")["q90"] if iv is not None else pd.Series(dtype=float))
    pred["q"] = pred["semana_t1"].map(q)
    pred["inf"] = np.expm1(np.maximum(pred["y"] - pred["q"], 0))
    pred["sup"] = np.expm1(pred["y"] + pred["q"])
    h = data.historia()
    mercado, cod = corredor.split("|")
    hist = h[(h["mercado"] == mercado) & (h["cod_mpio"] == cod)].sort_values("semana_t1") if h is not None else pd.DataFrame()
    fig = plots.serie_prediccion(hist, pred, data.nombre(modelo))
    fig.add_vline(x=semana, line_color=plots.TEXTO_2, line_width=1, line_dash="dot")

    i = int(np.flatnonzero(meta["semana_t1"].to_numpy() == semana)[0])
    r, real = pred.iloc[i], meta.iloc[i]
    alerta = inference.es_interrupcion([r["y"]])[0]
    rango = (f"entre {r['inf']:.2f} y {r['sup']:.2f}" if not np.isnan(r["q"]) else "sin intervalo (primeras 8 semanas)")
    resumen = html.Div(className="rejilla", children=[
        html.Div(className="tarjeta", children=[html.Div(f"{r['razon']:.2f}".replace(".", ","), className="cifra"),
                                                 html.Div(f"razón pronosticada para la semana del {semana}", className="cifra-etiqueta")]),
        html.Div(className="tarjeta", children=[
            html.Span("Alerta de interrupción" if alerta else "Semana normal",
                      className="pastilla " + ("pastilla-roja" if alerta else "pastilla-verde")),
            html.Div(f"Intervalo 90 %: {rango}".replace(".", ","), className="cifra-etiqueta")]),
        html.Div(className="tarjeta", children=[html.Div(f"{np.expm1(real['y_real']):.2f}".replace(".", ","), className="cifra"),
                                                 html.Div("razón observada esa semana", className="cifra-etiqueta")]),
    ])
    ap = explain.oclusion(modelo, arr["x"][i:i + 1], arr["covariables"][i:i + 1], arr["categoricas"][i:i + 1])
    return fig, resumen, plots.aportes(ap)
