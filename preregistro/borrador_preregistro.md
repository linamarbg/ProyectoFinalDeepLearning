# Preregistro del Entregable 1: BORRADOR

**Estado:** borrador. No tiene validez hasta que Lina y Camilo llenen lo marcado como PENDIENTE y lo fechen, antes de la corrida definitiva. No contiene ningún resultado del piloto ni de la prueba.

**Fecha de cierre:** PENDIENTE
**Commit del código:** PENDIENTE

## 1. Problema

- **Tipo:** series de tiempo, modelo global con covariables, horizonte de 1 semana.
- **Objetivo:** `y_reg = log1p(tasa_t1 / base8)`. Una interrupción es `y_reg < ln(1,5)`.
- **Unidad de independencia:** el corredor (`mercado` + `cod_mpio`); en la inferencia, la semana como bloque.

## 2. Datos y partición

- **Panel:** `panel_corredores.parquet`, SHA-256 `30ead68472fc5718bf4c2a308db8e854a3f1329923c6f55adb6194da6b54b93d`.
- **Entrenamiento:** semanas objetivo hasta 2024-10-21.
- **Validación:** origen móvil, cuatro bloques de 52 semanas con hueco de 8.
- **Parada temprana:** último bloque interno de cada entrenamiento, con hueco de 8.
- **Prueba:** de 2025-01-06 a 2025-12-29, congelada en `preregistro/hash_prueba.json`. Se evalúa una vez por corrida, con el modelo y los hiperparámetros ya fijados.

## 3. Entradas

- **Ventana:** 52 semanas, con los canales `nivel`, `observado` e `iniciado`.
- **Covariables:** lista cerrada de `src/config.py`, sin `antig_sem`. Imputación con mediana de entrenamiento e indicadores de ausencia.
- **Ajuste:** escalado y vocabularios solo con las filas que entrenan los pesos de cada corrida.

## 4. Métricas y margen

- **Primaria:** MAE. **Secundarias:** RMSE, MASE y AUC de interrupción.
- **Referencias ingenuas:** persistencia e ingenuo estacional, más la mediana del entrenamiento como contexto (`resultados/referencias_validacion.csv`).
- **Margen δ:** δ = 0,0032, el 1 % del MAE de la mejor referencia ingenua en validación, que es la mediana del entrenamiento (0,3188). Acordado por Lina y Camilo el 2026-11-08 y registrado en `DECISIONES.md`.

## 5. Modelos base

PENDIENTE: los tres modelos de `literatura/modelos_seleccionados.md`, con su configuración y las referencias que la respaldan.

- **Espacio de búsqueda y presupuesto:** PENDIENTE; el mismo método y presupuesto para los tres.
- **Pérdida, optimizador, tamaño de lote, épocas y paciencia:** PENDIENTE; deben venir de la literatura o de una configuración mínima justificada.

## 6. Piloto

- **Diseño:** al menos 5 semillas por modelo, las mismas para todos, en el bloque de validación PENDIENTE.
- **Semillas:** PENDIENTE; se declaran antes de correr.
- **Reporte:** media, desviación estándar y coeficiente de variación del MAE; `σ_d` de cada par y `δ/σ_d`.
- **Número de ejecuciones:** `R ≈ (z_{1-α/2} + z_{1-β})² σ_d² / δ²`, con `α = 0,05` y potencia 0,80. Nunca menos de 6, para que el Wilcoxon bilateral pueda llegar a `p < 0,05`.
- **Supuesto:** normalidad de las diferencias pareadas, verificada con Shapiro-Wilk. Si no se cumple, se usa la alternativa no paramétrica.
- **Si la diferencia mínima detectable supera δ:** se amplía el diseño o se declara como limitación.

## 7. Resultado del piloto

PENDIENTE: se llena desde `resultados/piloto_por_modelo.csv` y `resultados/piloto_por_par.csv`. Número de ejecuciones definitivas: PENDIENTE.

## 8. Análisis confirmatorio

Según `estadistica/README.md`: comparaciones pareadas por semilla con corrección de Holm, Friedman con Nemenyi, Diebold-Mariano con la corrección HLN sobre la pérdida semanal, Ljung-Box y BDS sobre los residuos, intervalos por bootstrap de bloques, y TOST o ROPE con δ si se quiere afirmar equivalencia.

## 9. Lo que se declara desde ya

- 2025 ya se usó como prueba en el curso de Machine Learning, así que no es una prueba ciega para los autores.
- El EDA comparó las covariables de 2025 con el entrenamiento, como pide el enunciado.
- PENDIENTE de revisar: el EDA también calculó el desplazamiento del objetivo con 2025 (`psi_y_reg`).
- La ventana de 52 semanas se eligió midiendo en las últimas 52 semanas del entrenamiento, el mismo bloque k4 de validación.
- La definición de persistencia se fijó después de comparar variantes en validación; todas están en `resultados/referencias_validacion.csv`.
- El tamizaje de título y resumen se hizo con asistencia de IA en las cuatro bases, sin lectura humana registro por registro. En Web of Science e IEEE Xplore, a cargo de Lina, fueron reglas automáticas escritas con asistencia de IA y adoptadas en bloque, y esa herramienta falló los casos dudosos. En Scopus y arXiv, a cargo de Camilo, una herramienta de IA hizo el tamizaje, el fallo de dudosos y la extracción a pedido suyo, con criterios escritos antes y auditoría por muestra.
- La herramienta del lado de Lina también propuso cómo resolver los 34 desacuerdos dentro del período y extrajo los modelos de los 60 estudios que faltaban. El acuerdo entre los dos tamizajes (κ = 0,91) compara dos procedimientos asistidos por IA, no dos revisores humanos. El detalle está en `literatura/protocolo_tamizaje_lina.md`. PENDIENTE: que `literatura/protocolo_tamizaje_camilo.md` declare su parte.
- El filtro 2018-2026 se acordó después de los dos tamizajes y de ver que no cambiaba las tres familias más nombradas en los resúmenes de los estudios de Camilo.
- El margen δ se ancló primero a la persistencia y se cambió a la mediana del entrenamiento después de ver los MAE de las referencias en validación, antes de correr cualquiera de los tres modelos.
