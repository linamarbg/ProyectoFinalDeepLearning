# Pipeline

Código común para entrenar y evaluar los modelos. Los tres modelos están en `modelos.py`, con el diseño provisional del borrador de Camilo; el definitivo saldrá de `literatura/modelos_seleccionados.md`.

## Archivos

| Archivo | Qué hace |
| --- | --- |
| `descargar_datos.py` | Deja los datos en `datos/` y verifica su SHA-256: desde la carpeta privada de Drive o armándolos desde el DANE |
| `armado_panel/` | Scripts del Entregable 1 que arman el panel desde los microdatos del DANE |
| `config.py` | Rutas, partición, ventana y lista cerrada de variables de entrada |
| `datos.py` | Carga el panel y define los pliegues. Por defecto no lee 2025 |
| `ventanas.py` | Arma los canales por corredor y ajusta las covariables solo en entrenamiento |
| `metricas.py` | MAE, RMSE, MASE y AUC de interrupción |
| `referencias.py` | Persistencia e ingenuo estacional en validación |
| `entrenamiento.py` | Bucle de PyTorch: semillas, parada temprana y checkpoints |
| `correr.py` | Corre un modelo en un bloque o en la prueba final, de los datos al registro |
| `piloto.py` | Corre el piloto y calcula la variabilidad y el número de ejecuciones |
| `salidas.py` | Escribe predicciones y tablas de métricas |
| `congelar_prueba.py` | Guarda y verifica el hash del conjunto de prueba |
| `prueba_humo.py` | Prueba la cadena completa con un modelo trivial |
| `modelos.py` | MLP, LSTM y CNN con la cabeza común, según `literatura/modelos_seleccionados.md`, y la referencia lineal de contexto (`lineal`) |
| `medir_tiempo.py` | Mide los segundos por época de cada modelo en el pliegue k4, con datos sintéticos |
| `busqueda.py` | Sortea, entrena y elige las configuraciones de la búsqueda de hiperparámetros en k4 |
| `colab_prueba_gpu.ipynb` | Corre la prueba de humo en Colab con GPU y Drive, sin tokens |
| `colab_tiempos.ipynb` | Corre `medir_tiempo.py` en Colab con GPU |
| `colab_busqueda.ipynb` | Corre la búsqueda en Colab con GPU; se puede retomar |
| `pruebas/` | Pruebas automáticas. Ninguna lee 2025 |

## Uso

Los autores copian los datos desde su carpeta privada de Drive:

```bash
python3 src/descargar_datos.py --desde CARPETA
```

Cualquier otra persona los arma desde los microdatos públicos del DANE, con un entorno que tenga `armado_panel/requirements.txt`. Descarga unos 1,8 GB, y el panel sale idéntico al de los autores. Los pasos están en `armado_panel/README.md`.

```bash
python3 src/descargar_datos.py --dane --python RUTA_AL_PYTHON
```

El panel armado no se publica: las condiciones del catálogo del DANE piden su visto bueno escrito para poner los datos a disposición de múltiples usuarios.

```bash
python3 src/referencias.py
```

```bash
python3 -m pytest src/pruebas
```

`pytest` no está en `requirements.txt`, porque solo hace falta para desarrollar.

Las referencias son deterministas: quien corra `referencias.py` obtiene las mismas predicciones, en `resultados/predicciones/`. Al compararlas con `estadistica/ejecutar_comparacion.py`, hay que pasar `--referencias persistencia,ingenuo_estacional,mediana_entrenamiento`; lo que no esté en esa lista se trata como una red.

## Cómo conectar un modelo

Un modelo es un `nn.Module` que recibe un `Lote` y devuelve un tensor `(lote,)` con el pronóstico de `y_reg`. Se construye a partir de las dimensiones de los datos:

```python
def fabrica(d):
    # d: ventana, n_canales, n_covariables, cardinalidades
    return MiModelo(d)

cfg = ConfigEntrenamiento(modelo="mi_modelo", semilla=1, pliegue=4, tasa_aprendizaje=...,
                          tamano_lote=..., max_epocas=..., paciencia=...)
metricas = correr_pliegue(fabrica, cfg, cargar_panel())
```

| Campo de `Lote` | Forma | Contenido |
| --- | --- | --- |
| `x` | `(lote, ventana, 3)` | `nivel`, `observado` e `iniciado`, de la semana más antigua a t |
| `covariables` | `(lote, n_covariables)` | Variables de la fila t, escaladas, seguidas de los indicadores de ausencia |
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
| Resumen del piloto | `resultados/piloto_por_modelo.csv` y `piloto_por_par.csv` | Sí |
| Predicciones de la prueba | `resultados/predicciones/prueba/<modelo>_s<semilla>.parquet` | No |
| Evaluaciones de la prueba | `resultados/evaluaciones_prueba.csv` | Sí |

Si se corta la sesión, basta volver a correr con la misma configuración: continúa desde la última época. Con otra configuración da error, para no mezclar corridas.

## Del piloto a la prueba

1. **Piloto:** `correr_piloto` corre cada modelo con al menos 5 semillas en un bloque de validación. Después, `python3 src/piloto.py --delta <δ> --pliegue 4 --modelos a,b,c` calcula media, desviación, coeficiente de variación, `σ_d`, `δ/σ_d`, el número de ejecuciones y la diferencia mínima detectable. Usa la aproximación normal que pide el enunciado; `estadistica/comparacion.py` usa la t exacta, que con pocas semillas pide algo más. Por eso `corridas_requeridas` nunca baja de 6.
2. **Preregistro:** se completa y se fecha `preregistro/borrador_preregistro.md` antes de la corrida definitiva.
3. **Prueba:** `correr_prueba(fabrica, cfg, confirmar=True)`, con `pliegue=0`. Verifica el hash y se niega a evaluar dos veces la misma corrida. Si la sesión se corta durante el entrenamiento, se retoma sin gastar la evaluación; una falla durante la evaluación sí la gasta.

## Entradas

Siguen la propuesta de Camilo en `eda/decisiones_para_modelos.md`.

- **Ventana:** 52 semanas, porque cubre el ciclo anual. Se eligió midiendo en las últimas 52 semanas del entrenamiento, el mismo bloque k4 que luego evalúa los modelos; hay que declararlo en el preregistro.
- **Historia:** tres canales por semana τ. `nivel` es `log1p(tasa_τ / base8_t)`, o 0 si no hay dato. `observado` vale 1 si el panel permite conocer la tasa de τ, por la fila τ o por la fila τ-1. `iniciado` vale 1 desde la primera aparición del corredor. No se interpola, no se rellena hacia adelante y no se descartan filas con la ventana incompleta.
- **Covariables:** las demás variables de la fila t, sin `antig_sem`. Los faltantes se imputan con la mediana de entrenamiento, y `frac_caida_mpio_t`, `frac_caida_vec_t`, `tasa_int_vec26` y `ratio_t_1` llevan un indicador de ausencia.
- **Opcionales no incluidos:** las fracciones de caída del mercado y nacional por semana de la ventana. Entran solo como covariables de t.

## Definiciones provisionales

Están aquí para que se puedan revisar. Hay que cerrarlas antes del preregistro.

- **Persistencia:** `log1p(tasa_t / base8_t)`. Repite la tasa de t y la expresa sobre la base del objetivo.
- **Ingenuo estacional:** el `y_reg` de la fila t-52; si no existe, la persistencia.
- **Escala del MASE:** el MAE de la persistencia en las filas que entrenan los pesos del bloque. Es una sola para todo el panel. `estadistica/ejecutar_comparacion.py` usa todo el entrenamiento, así que en validación da un MASE un poco distinto; en la prueba final deben coincidir.
- **Parada temprana:** usa el último bloque interno de `pliegues_internos`. Esas filas no entrenan los pesos, y el modelo no se vuelve a entrenar con ellas.
- **Optimizador:** Adam, con reducción opcional de la tasa de aprendizaje. Si la literatura usa otro, hay que agregarlo.
- **Pérdida:** MAE por defecto; también admite Huber y MSE. Debe ser la misma para los tres modelos.

## Pendiente

- `eda/resultados/huellas.json` trae otro hash de la prueba, calculado con otro método. El oficial es el de `preregistro/hash_prueba.json`, que cubre todas las columnas crudas, y falta alinear el EDA.
- Los tres modelos, que salen de `literatura/modelos_seleccionados.md`.
