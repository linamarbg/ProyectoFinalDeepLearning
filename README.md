# Dashboard: pronóstico del abastecimiento semanal (SIPSA-A)

Copia de despliegue del dashboard del proyecto final de Deep Learning de Lina Margarita Buelvas y
Camilo Molina Guerrero. El código fuente, el entrenamiento y el informe están en el repositorio del
proyecto (`linamarbg/ProyectoFinalDeepLearning`, carpetas `app.py`, `pages/` y `dashboard/`). Esta
copia existe porque Render solo despliega repositorios conectados a su app de GitHub.

Trae solo lo que la app necesita para inferir en CPU:

- **Artefactos:** los ONNX de los 15 modelos en `artifacts/<modelo>_s1/`, con su `metadata.json` y la
  verificación de hash. N-BEATS va en INT8, equivalente por TOST con δ.
- **Datos de la predicción en vivo:** `data/dashboard/` (24 rutas de 2025, transformadas).
- **Resultados que muestra:** los archivos de `eda/resultados/` y `resultados/`.

No trae el panel, los checkpoints ni el código de entrenamiento.

```bash
pip install -r requirements-app.txt
python app.py                                    # local
gunicorn app:server                              # como en Render (render.yaml)
python dashboard/prueba_humo.py --url <url>      # prueba de humo
```

En la prueba local con gunicorn, los 15 modelos respondieron. El pico de memoria fue de 364 MB, con
TFT y una sola sesión ONNX a la vez, por debajo de los 512 MB del plan gratuito.
