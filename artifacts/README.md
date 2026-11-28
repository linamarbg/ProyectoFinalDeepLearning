# Artefactos del modelo original

Cada carpeta `original_s<semilla>/` sale de `src/exportar.py` después de la corrida definitiva y trae:

| Archivo | Contenido |
| --- | --- |
| `pesos.pt` | `state_dict` del modelo que evaluó 2025 (segunda etapa, todo el entrenamiento); se carga con `weights_only=True` |
| `transformador.json` | medianas, medias, desvíos y vocabularios ajustados con las filas hasta FIN_TRAIN |
| `metadata.json` | constructor y argumentos, dimensiones, entradas y salida, configuración y entorno del entrenamiento, hashes SHA-256 de los dos archivos, del checkpoint y de las predicciones de referencia, hash de la prueba y resultado de la ida y vuelta |

Para pronosticar con un artefacto:

```python
from exportar import cargar
art = cargar("artifacts/original_s1")          # verifica los hashes
pred = art.predecir(panel, filas)              # y_pred, razon_pred = expm1(y_pred), interrupcion_pred
```

La ida y vuelta (cargar y volver a pronosticar 2025) debe dar las predicciones registradas por la
corrida con diferencia máxima de `exportar.TOLERANCIA` en y_reg; si no, la carpeta no se escribe.
Las pruebas con datos sintéticos están en `src/pruebas/test_exportar.py`.

Todavía no hay carpetas: la corrida definitiva del modelo original no se ha hecho.
