# Presentación de la sustentación

`sustentacion_e3.pptx` se genera; no se edita a mano. Ninguna cifra está escrita en el código.

```bash
python presentacion/datos_presentacion.py --definitiva <carpeta de la definitiva del original>   # escribe datos.json
NODE_PATH=<node_modules con pptxgenjs> APPLY_THEME=<apply_theme.js> node presentacion/armar_presentacion.js
```

`datos_presentacion.py` busca cada archivo de resultados primero en la rama y después en las ramas de
los PR abiertos. `datos.json` guarda de dónde salió cada cifra, en la clave `fuentes`. Las
diapositivas cuyos resultados todavía no existen, como el veredicto de R3, salen marcadas como
«pendiente». Basta con volver a correr los dos comandos cuando lleguen los resultados.

Hay 19 diapositivas más 3 de respaldo para 20 minutos, con el reparto de la sección 13 del enunciado: problema y EDA,
benchmark y demostración, modelo original, validación y cierre. Las notas del orador dicen cuánto
dura cada bloque.

El guion de la defensa, con el reparto, las ideas clave y las respuestas a las preguntas difíciles, está en
`guion_defensa.md`.
