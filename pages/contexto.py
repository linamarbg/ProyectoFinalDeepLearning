"""Sección 1: contexto. Narrativa estática con las cifras clave leídas de los archivos del proyecto."""
from __future__ import annotations

import dash
from dash import html

from dashboard import data

dash.register_page(__name__, path="/", name="Contexto", title="Contexto · Abastecimiento SIPSA-A")


def _cifra(valor: str, etiqueta: str) -> html.Div:
    return html.Div(className="tarjeta", children=[html.Div(valor, className="cifra"),
                                                     html.Div(etiqueta, className="cifra-etiqueta")])


def _miles(x: float) -> str:
    return f"{int(x):,}".replace(",", ".")


def layout():
    d, g, lim = data.descripcion(), data.general(), data.limitacion()
    cifras = []
    if g:
        cifras.append(_cifra(f"{100 * g['objetivo']['prevalencia_interrupcion']:.1f} %".replace(".", ","),
                             "de las semanas del entrenamiento son de interrupción: el corredor recibe menos "
                             "de la mitad de lo habitual"))
    if d:
        cifras += [_cifra(_miles(d["corredores"]), f"corredores municipio → central mayorista, en {d['mercados']} mercados"),
                   _cifra(_miles(d["filas"]), f"semanas-corredor de {d['primera_semana_objetivo'][:4]} a "
                                              f"{d['ultima_semana_objetivo'][:4]}")]
    razones = ""
    if lim:
        r = [lim[m]["razon"] for m in ("tft", "patchtst", "nbeats") if m in lim]
        razones = f"{min(r):.2f} a {max(r):.2f}".replace(".", ",")
        cifras.append(_cifra(razones + " ×", "más error en las semanas de interrupción que en el resto, en los tres "
                                             "mejores modelos publicados"))
    return html.Div([
        html.Div(className="hero", children=[
            html.Div(className="hero-texto", children=[
                html.Div("Sección 1 · Contexto", className="sobretitulo"),
                html.H1("¿Cuánto alimento llegará la próxima semana a cada central mayorista?"),
                html.P(className="entradilla", children=(
                    "Las centrales mayoristas de Colombia reciben cada semana miles de cargas de alimentos desde "
                    "cientos de municipios. El DANE las registra en el SIPSA. Este proyecto pronostica, con una semana "
                    "de anticipación, si el abastecimiento de cada ruta (un municipio de origen hacia una central) se "
                    "mantendrá o caerá a menos de la mitad de lo habitual.")),
            ]),
            html.Img(src=dash.get_asset_url("img/hero_corredor.svg"), className="ilustracion",
                     alt="Ilustración: un camión con frutas y verduras recorre una carretera entre montañas hacia una "
                         "central mayorista"),
        ]),
        html.Img(src=dash.get_asset_url("img/productos.svg"), className="banda-productos",
                 alt="Tomate, plátano, papa, aguacate, zanahoria, mazorca, naranja y cebolla"),
        html.Div(className="rejilla", children=cifras),
        html.H2("Por qué importa"),
        html.P("Una caída del abastecimiento en una central se traduce en escasez y en alzas de precio para millones "
               "de compradores. Anticipar qué rutas van a fallar permite reaccionar antes: buscar otros orígenes, "
               "programar el transporte o avisar a los comerciantes. Los modelos de pronóstico más usados aciertan "
               "bien en las semanas normales, pero se equivocan más justamente en las semanas que más importan: "
               "las de interrupción."),
        html.H2("Preguntas de investigación"),
        html.Ol([
            html.Li("¿Qué tan bien pronostican el abastecimiento semanal los modelos de aprendizaje profundo "
                    "publicados, frente a referencias simples?"),
            html.Li("¿El error de esos modelos es mayor en las semanas de interrupción? (Sí: entre "
                    + (razones or "—") + " veces el del resto.)"),
            html.Li("¿Un modelo que separa explícitamente el régimen de interrupción del régimen normal "
                    "reduce el error de forma estadísticamente verificable?"),
        ]),
        html.H2("Los datos"),
        html.Div(className="rejilla-2", children=[
            html.Div(className="tarjeta", children=[
                html.H3("Ficha"),
                html.Ul([
                    html.Li("Fuente: DANE, SIPSA componente de abastecimiento (SIPSA-A), microdatos públicos, "
                            "catálogo 697."),
                    html.Li("Unidad: un corredor (municipio de origen → central) en una semana."),
                    html.Li("Objetivo: y = log(1 + abastecimiento de t+1 / promedio de las 8 semanas previas)."),
                    html.Li("Interrupción: la razón cae por debajo de 0,5."),
                    html.Li("Partición: entrenamiento hasta octubre de 2024, 8 semanas de hueco y prueba en 2025, "
                            "congelada con su hash."),
                ]),
                html.Div("Detalle completo en DATA_STATEMENT.md.", className="fuente"),
            ]),
            html.Div(className="tarjeta", children=[
                html.H3("Pipeline metodológico"),
                html.Ol([
                    html.Li("Microdatos del DANE → panel semanal de corredores, sin información del futuro."),
                    html.Li("Auditoría de fuga de información y EDA."),
                    html.Li("Revisión sistemática de la literatura → los 10 modelos publicados más relevantes."),
                    html.Li("Búsqueda de hiperparámetros en validación de origen móvil (4 bloques)."),
                    html.Li("Corrida definitiva con varias semillas y una sola evaluación en 2025."),
                    html.Li("Comparación con pruebas preregistradas y corrección de Holm."),
                ]),
            ]),
        ]),
        html.H2("Límites y ética"),
        html.Ul([
            html.Li("Los datos son agregados por ruta y semana: no identifican personas ni comerciantes."),
            html.Li("Solo se pronostican los corredores regulares (con abastecimiento en al menos 4 de las 8 semanas "
                    "previas); las rutas esporádicas quedan fuera."),
            html.Li("Corabastos y la Central Mayorista de Antioquia concentran una parte grande de los datos: "
                    "un buen error global puede esconder un mal desempeño en centrales pequeñas."),
            html.Li("2025 ya se había usado como prueba en un curso anterior; se declara en el informe."),
            html.Li("Es un trabajo académico: no reemplaza la información oficial ni sirve para decisiones de "
                    "política sin una validación aparte."),
        ]),
        html.H2("Autores y referencias"),
        html.P("Lina Margarita Buelvas y Camilo Molina Guerrero, doctorado en ingeniería, curso de Deep Learning (2026). "
               "El informe completo, con métodos, pruebas y referencias, está en el Jupyter Book del proyecto."),
    ])
