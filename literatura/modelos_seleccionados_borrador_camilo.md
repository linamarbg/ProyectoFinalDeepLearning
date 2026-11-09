# Modelos seleccionados: borrador de Camilo

Fecha: 2026-11-08. Es una propuesta para discutir con Lina. Cuando la acordemos, pasa a
`literatura/modelos_seleccionados.md`, que es el archivo que lee `src/`. Todas las cifras salen de
`conteo_modelos.json`, `extraccion_texto_completo.csv` y `configuraciones_texto_completo.json`.

## 1. Selección

Las tres familias de redes más usadas en la literatura tamizada son **LSTM, MLP y CNN**. Encabezan
los tres conteos de sensibilidad que fijamos antes de leer los textos completos:

| Conteo | LSTM | MLP/ANN | CNN | 4.º |
| --- | --- | --- | --- | --- |
| Todos los estudios (480) | 246 | 167 | 69 | Transformer (59) |
| Nivel A (164) | 122 | 63 | 61 | GRU (49) |
| Solo texto completo (90) | 63 | 38 | 31 | Transformer (27) |

El conteo conjunto de Lina (490 estudios, con WoS e IEEE) da el mismo grupo de tres. Solo en el
nivel A, el orden de MLP y CNN se invierte.

Las tres cubren tres formas distintas de leer la ventana de 52 semanas:

- **MLP:** sin estructura temporal; trata la ventana como un vector.
- **LSTM:** recurrencia, con memoria de largo plazo.
- **CNN 1D:** filtros locales sobre la ventana.

Esa diferencia hace que la comparación sea informativa y no tres variantes de la misma idea.

## 2. Estudios que los respaldan

Diez estudios con texto completo comparan las tres arquitecturas en series agroalimentarias:

| Id | Año | Tema | Identificador |
| --- | --- | --- | --- |
| S1-0101 | 2026 | Inflación de alimentos | doi:10.1038/s41598-026-34993-w |
| S1-0610 | 2025 | Ventas | doi:10.1145/3729706.3729746 |
| S1-0718 | 2025 | Futuros agrícolas | doi:10.1016/j.asoc.2025.114049 |
| S1-0863 | 2025 | Precios de hortalizas para ensalada | doi:10.1590/0103-8478cr20240444 |
| S1-0885 | 2025 | Precios de productos agrícolas | doi:10.1371/journal.pone.0337103 |
| S1-1151 | 2024 | Producción de leche nacional | doi:10.1016/j.compag.2024.108933 |
| S1-1162 | 2024 | Precios de hortalizas en Beijing | doi:10.1371/journal.pone.0304881 |
| S1-1181 | 2023 | Producción de alimentos | doi:10.1007/s44230-023-00046-y |
| A1-01 | 2025 | Futuros de maní | arXiv:2501.16697 |
| A1-14 | 2026 | Demanda en la cadena del café | arXiv:2606.08314 |

Los demás estudios que usan cada familia están en `extraccion_texto_completo.csv` (columna
`familias`).

## 3. Lo que hacen los estudios

Extraído de los 90 textos completos por `scripts_camilo/configuraciones.py`. Los conteos son
estudios que mencionan cada opción. Los valores numéricos son menciones dentro de esos estudios, así
que un mismo estudio puede aportar varias.

| | LSTM (63 estudios) | MLP (38) | CNN (31) |
| --- | --- | --- | --- |
| Optimizador | Adam 47, SGD 7 | Adam 19, SGD 6 | Adam 25 |
| Pérdida declarada | MSE 17, MAE 5, Huber 5 | MSE 8, MAE 3 | MSE 11, MAE 4, Huber 4 |
| Tasa de aprendizaje (mediana) | 0,001 | 0,001 | 0,001 |
| Épocas (mediana; moda) | 100; 50 | 50; 50 | 50; 50 |
| Tamaño de lote (moda) | 32 | 32 | 32 |
| Unidades o filtros (moda) | 64 | 10 | 64 |
| Capas (moda) | 2 | 3 | 2 |
| Dropout / parada temprana | 25 / 27 | 14 / 10 | 11 / 12 |
| Búsqueda de hiperparámetros | metaheurística 24, grid 16, bayesiana 16 | metaheurística 18, grid 9 | metaheurística 9, grid 7 |

Límites de esta extracción:

- Los conteos de `tanh` y `sigmoid` reflejan en gran parte la descripción de las compuertas de la
  LSTM, no la activación elegida.
- La ventana de entrada solo se detectó en 25, 13 y 13 menciones, con medianas de 7, 5 y 4 pasos.
  Casi todos esos estudios usan series diarias o mensuales, así que no se traslada a nuestro caso.
  Nuestra ventana de 52 semanas viene del EDA.

## 4. Propuesta de configuración para nuestro pipeline

Las tres reciben el mismo `Lote` de `src/`:

- `x`: forma (lote, 52, 3), con `nivel`, `observado` e `iniciado`;
- las covariables;
- los *embeddings* de `mercado`, `depto_origen`, `cod_mpio` y `grupo_dom`.

Las tres terminan en la misma cabeza: concatenan su representación de la ventana con las covariables
y los *embeddings*, y aplican una capa densa a una salida.

- **MLP:** aplana la ventana (52 × 3), seguido de 2 o 3 capas densas con ReLU y *dropout*.
- **LSTM:** 1 o 2 capas sobre la secuencia; se usa el último estado oculto.
- **CNN 1D:** 2 bloques de convolución (*kernel* 3 o 5) con ReLU, seguidos de *pooling* global.

**Comunes a los tres**, para que la comparación sea justa:

- Adam con tasa inicial en {1e-4, 3e-4, 1e-3}, la moda de la literatura y sus vecinos.
- Pérdida MAE, porque es la métrica primaria de DECISIONES.md. La literatura usa más MSE; lo
  declaramos como decisión propia.
- Parada temprana con el bloque interno de `src/`; máximo 100 épocas y paciencia 10.
- Tamaño de lote 512. La literatura usa 32 con series de cientos de puntos; nuestro panel tiene
  más de 600.000 filas de entrenamiento, y con 32 cada época sería impráctica. Lo declaramos como
  desviación justificada por el tamaño de los datos.
- Búsqueda aleatoria con el mismo presupuesto para los tres (por ejemplo, 20 configuraciones por
  modelo en el bloque k4), sobre este espacio:

| Hiperparámetro | MLP | LSTM | CNN |
| --- | --- | --- | --- |
| Unidades o filtros | {64, 128, 256} | {32, 64, 128} | {32, 64, 128} |
| Capas o bloques | {2, 3} | {1, 2} | {2, 3} |
| *Kernel* | — | — | {3, 5} |
| *Dropout* | {0, 0,1, 0,3} | {0, 0,1, 0,3} | {0, 0,1, 0,3} |
| Tasa de aprendizaje | {1e-4, 3e-4, 1e-3} | {1e-4, 3e-4, 1e-3} | {1e-4, 3e-4, 1e-3} |

Los rangos centran la moda de la literatura (64 unidades, 2 capas, 0,001) y la amplían un paso hacia
cada lado. La literatura usa con frecuencia metaheurísticas (PSO, algoritmos genéticos); preferimos
la búsqueda aleatoria porque es reproducible, se puede fijar con la semilla y no añade otra fuente
de variación entre modelos.

## 5. Por decidir con Lina

1. Confirmar las tres familias.
2. Confirmar la pérdida MAE frente a la MSE.
3. Fijar el presupuesto de búsqueda (número de configuraciones) y el bloque donde se hace.
4. Fijar el tamaño de lote, según la memoria de la GPU en Colab.
