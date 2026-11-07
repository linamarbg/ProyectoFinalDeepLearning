# Pipeline

Código común para entrenar y evaluar los modelos. No define ninguna arquitectura: los tres modelos saldrán de `literatura/modelos_seleccionados.md`.

## Archivos

| Archivo | Qué hace |
| --- | --- |
| `descargar_datos.py` | Descarga los datos y verifica su SHA-256 |
| `config.py` | Rutas, partición, ventana provisional y lista cerrada de variables de entrada |
| `datos.py` | Carga el panel y define los pliegues. Por defecto no lee 2025 |
| `ventanas.py` | Arma las ventanas por corredor y ajusta el escalado solo en entrenamiento |
| `metricas.py` | MAE, RMSE, MASE y AUC de interrupción |
| `referencias.py` | Persistencia e ingenuo estacional en validación |
| `entrenamiento.py` | Bucle de PyTorch: semillas, parada temprana y checkpoints |
| `correr.py` | Corre un modelo en un bloque, de los datos al registro |
| `salidas.py` | Escribe predicciones y tablas de métricas |
| `congelar_prueba.py` | Guarda y verifica el hash del conjunto de prueba |
| `prueba_humo.py` | Prueba la cadena completa con un modelo trivial |
| `colab_prueba_gpu.ipynb` | Corre la prueba de humo en Colab con GPU y Drive |
| `pruebas/` | Pruebas automáticas. Ninguna lee 2025 |

## Uso

```bash
python3 src/descargar_datos.py
```

```bash
python3 src/referencias.py
```

```bash
python3 -m pytest src/pruebas
```

`pytest` no está en `requirements.txt`, porque solo hace falta para desarrollar.

Las referencias son deterministas: quien corra `referencias.py` obtiene las mismas predicciones, en `resultados/predicciones/`.

## Cómo conectar un modelo

Un modelo es un `nn.Module` que recibe un `Lote` y devuelve un tensor `(lote,)` con el pronóstico de `y_reg`. Se construye a partir de las dimensiones de los datos:

```python
def fabrica(d):
    # d: ventana, n_dinamicas, n_estaticas, cardinalidades
    return MiModelo(d)

cfg = ConfigEntrenamiento(modelo="mi_modelo", semilla=1, pliegue=4, tasa_aprendizaje=...,
                          tamano_lote=..., max_epocas=..., paciencia=...)
metricas = correr_pliegue(fabrica, cfg, agregar_rezago(cargar_panel()))
```

| Campo de `Lote` | Forma | Contenido |
| --- | --- | --- |
| `x` | `(lote, ventana, n_dinamicas)` | Historia, de la semana más antigua a t |
| `mascara` | `(lote, ventana)` | `True` si esa semana existe para el corredor |
| `estaticas` | `(lote, n_estaticas)` | Distancia y atributos fijos del corredor |
| `categoricas` | `(lote, 4)` | `mercado`, `depto_origen`, `cod_mpio`, `grupo_dom`; 0 es una categoría nueva |
| `y` | `(lote,)` | Objetivo |

## Dónde queda cada salida

En Colab, `DIR_SALIDA` apunta a la carpeta de Drive. Sin esa variable, todo queda dentro del repositorio.

| Salida | Ruta | ¿Va a git? |
| --- | --- | --- |
| Checkpoints | `checkpoints/<modelo>_p<pliegue>_s<semilla>.pt` | No |
| Predicciones | `resultados/predicciones/<modelo>_s<semilla>.parquet` | No |
| Registro de cada corrida | `resultados/corridas/<corrida>.json` y `<corrida>_curvas.csv` | Sí |
| Métricas por corrida | `resultados/metricas_por_corrida.csv` | Sí |
| Referencias | `resultados/referencias_validacion.csv` | Sí |

Si se corta la sesión, basta volver a correr con la misma configuración: continúa desde la última época. Con otra configuración da error, para no mezclar corridas.

## Definiciones provisionales

Están aquí para que se puedan revisar. Hay que cerrarlas antes del preregistro.

- **Ventana:** 26 semanas, hasta que Camilo la defina en `eda/decisiones_para_modelos.md`.
- **Faltantes:** una semana sin fila queda en cero y con la máscara en `False`. Un valor faltante en una fila existente se imputa con la media de entrenamiento.
- **Persistencia:** `log1p(tasa_t / base8_t)`. Repite la tasa de t y la expresa sobre la base del objetivo.
- **Ingenuo estacional:** el `y_reg` de la fila t-52; si no existe, la persistencia.
- **Escala del MASE:** el MAE de la persistencia en las filas que entrenan los pesos del bloque. Es una sola para todo el panel.
- **Parada temprana:** usa el último bloque interno de `pliegues_internos`. Esas filas no entrenan los pesos, y el modelo no se vuelve a entrenar con ellas.
- **Optimizador:** Adam, con reducción opcional de la tasa de aprendizaje. Si la literatura usa otro, hay que agregarlo.

## Pendiente para la corrida definitiva

- Evaluar 2025 una sola vez por corrida. Falta el código que lo haga cumplir; hoy ninguna ruta del pipeline lo evalúa.
- Verificar el hash con `congelar_prueba.py` antes de esa evaluación.
