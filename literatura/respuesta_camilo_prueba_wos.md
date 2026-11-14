# Respuesta de Camilo a la búsqueda de prueba en Web of Science

Fecha: 2026-11-07. Responde a `literatura/registros/prueba_wos_2026-11-07.md` (rama `lina/pipeline`).

Las tres decisiones son propuestas de Camilo. Cuando Lina esté de acuerdo, pasan a `DECISIONES.md`.

## 1. Cadena definitiva

Propongo la cadena C con dos cambios.

**Agregar términos de volumen y abastecimiento.** Con la cadena C, la primera página trae sobre todo
estudios de precios, y nuestro objetivo es el volumen que llega a las centrales. Se agrega
`"supply"`, `arrival*`, `shipment*` y `volume` al bloque de la variable pronosticada.

**No limitar los años.** La cadena D (2018–2026) solo quita 32 de 668 documentos. Ese corte habría que
justificarlo, y el tamizaje descarta igual los estudios sin redes profundas.

Propuesta para Web of Science:

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional" OR transformer*)
AND (forecast* OR "time series" OR "price prediction" OR "demand prediction" OR "supply prediction")
AND ("food supply" OR "food market*" OR "food price*" OR "agri-food" OR "agricultural product*"
     OR "agricultural commodit*" OR "agricultural price*" OR "agricultural supply chain*"
     OR "vegetable price*" OR "food arrival*" OR "market arrival*" OR "agricultural shipment*"
     OR "supply volume*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*))))
```

La misma lógica se traduce a Scopus (`TITLE-ABS-KEY`) y a arXiv. Antes de ejecutarla, conviene
correr esta cadena como prueba y anotar el número de resultados, igual que en
`prueba_wos_2026-11-07.md`.

## 2. ¿Cuentan los estudios de precios?

Sí. Propongo fijarlo como criterio antes del tamizaje.

- El objetivo de la revisión es identificar los tres modelos base de *deep learning* que más se usan
  como referencia para este tipo de problema. El tipo de problema es pronosticar series
  agroalimentarias (semanales o diarias) a partir de su propia historia. Precio, demanda y
  abastecimiento comparten esa estructura y las mismas arquitecturas de referencia.
- Si solo se admite abastecimiento, quedan muy pocos estudios para contar con qué frecuencia aparece
  cada modelo, y la selección sería frágil.

**Análisis de sensibilidad declarado de antemano.** El conteo se repite solo con los estudios que
pronostican volumen, abastecimiento o llegadas. Si los mismos tres modelos quedan arriba, la
selección es robusta. Si cambian, se reporta y se discute.

**Criterio de inclusión propuesto (I-1).** Estudios que pronostican una variable agroalimentaria
(precio, demanda, abastecimiento o volumen) en el tiempo y comparan al menos una red neuronal
profunda con otro modelo.

## 3. Uso previo de SIPSA

Propongo cuatro pasos:

1. Repetir la búsqueda de SIPSA en Scopus, SciELO y Redalyc, también en español: `SIPSA`, "Sistema
   de Información de Precios y Abastecimiento", "centrales mayoristas" AND Colombia. Los estudios
   colombianos sobre el tema suelen publicarse en español y en revistas que Web of Science no
   indexa.
2. Registrar cada búsqueda en `literatura/registros/busquedas.csv` (cadena, fecha, número de
   resultados).
3. Si no aparece ningún estudio de *deep learning* con SIPSA, declararlo como vacío en el informe:
   «no encontramos estudios que usen SIPSA-A con *deep learning*». Como advierte Lina, esto es
   ausencia de evidencia en título, resumen y palabras clave, no prueba de que no exista.
4. Apoyar la comparabilidad en el tipo de problema, no en el dataset. Los resultados se comparan con
   estudios que pronostican series agroalimentarias semanales con las mismas métricas (MAE, RMSE y
   MASE frente a referencias ingenuas).

## Formato de registro

Propongo usar los dos formatos con funciones distintas:

- **Pruebas para ajustar la cadena:** un `.md` como el de Lina, que explica el razonamiento.
- **Búsquedas definitivas:** una fila en `literatura/registros/busquedas.csv` y el archivo exportado
  con el nombre `<fuente>_<AAAA-MM-DD>_<id>`, que es lo que alimenta el diagrama PRISMA (ver
  `literatura/registros/README.md`).

## Otros dos puntos para acordar (no son de literatura)

**δ.** `DECISIONES.md` lo ancla al MAE de persistencia en la validación. En el EDA, la persistencia
(MAE 0,3457) queda peor que la mediana constante (0,3103) en las últimas 52 semanas del
entrenamiento (`eda/resultados/series_resultados.json`). Propongo acordar si δ se calcula sobre la
persistencia o sobre la mejor referencia ingenua.

**Licencia del panel.** Las condiciones generales del DANE permiten usar los microdatos citando la
fuente. No encontré la licencia específica de SIPSA-A en el catálogo ANDA. Conviene verificar si
permite redistribuir el panel derivado que publica el repositorio del curso de Machine Learning.
