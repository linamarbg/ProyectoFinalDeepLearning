"""El capítulo 5 se genera desde los archivos de resultados, sin huecos ni valores vacíos."""
import capitulo_resultados as C


def test_el_capitulo_sale_completo_desde_resultados():
    texto = C.armar()
    for titulo in ("## Corrida definitiva", "## Tabla de resultados en 2025", "## Pregunta 1", "## Pregunta 2",
                   "## Métricas secundarias", "## Lectura del resultado", "## Amenazas a la validez"):
        assert titulo in texto
    assert "nan" not in texto.lower().replace("financ", "")
    assert "{" not in texto and "}" not in texto


def test_el_archivo_guardado_coincide_con_lo_que_genera():
    assert C.SALIDA.read_text(encoding="utf-8") == C.armar()
