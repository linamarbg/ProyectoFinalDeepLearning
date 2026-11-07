# Registros de búsqueda de Camilo

Aquí van las exportaciones de Scopus y arXiv tal como salen de cada base. No se editan a mano.

## Cómo registrar una búsqueda

1. Exporta los resultados (Scopus: CSV con todos los campos, incluidos el resumen y las palabras
   clave; arXiv: Atom/XML o BibTeX) y guárdalos con el nombre
   `<fuente>_<AAAA-MM-DD>_<id>.<ext>`, por ejemplo `scopus_2026-11-08_S1.csv`.
2. Agrega una fila a `busquedas.csv`:
   - `cadena_exacta`: la cadena copiada de la base, sin reescribirla.
   - `campos`: por ejemplo TITLE-ABS-KEY.
   - `filtros`: años, tipo de documento e idioma.
   - `fecha_busqueda` y `resultados`: el número que mostró la base ese día.
   - `archivo_exportado`.
3. El número de filas del archivo exportado debe coincidir con `resultados`. Si no coincide (por
   ejemplo, porque Scopus limita la exportación), se anota en `filtros`.

El punto de partida es el borrador de cadena de `DECISIONES.md`. Si la cadena cambia, cada versión
es una búsqueda nueva con su propio `id_busqueda`.

## Tamizaje

Las decisiones las toma Camilo y quedan registradas en `literatura/tamizaje_camilo.csv`, con una
fila por registro único después de quitar duplicados por DOI y por título normalizado.

- `etapa`: `titulo_resumen` o `texto_completo`.
- `decision`: `incluir`, `excluir` o `dudoso`.
- `criterio`: el criterio de exclusión aplicado.
