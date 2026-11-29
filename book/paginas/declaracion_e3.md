# Declaración de autoría, contribuciones y uso de herramientas (Entregable 3)

> **Borrador para completar y firmar.** Las partes entre corchetes las escribe cada autor. Sin las dos
> firmas, esta página no está cerrada.

## Autores

Lina Margarita Buelvas y Camilo Molina Guerrero.

## Contribuciones

Según el historial de git, desde el 2026-11-24 hay 6 commits de Lina y 24 de Camilo, en ramas
distintas. Lo que sigue es lo que hay en el repositorio, por persona; cada uno lo corrige o lo
completa.

**Lina Margarita Buelvas** (ramas `lina/*`):
- semillas 9 y 10 de los 15 modelos, y el análisis del E2 repetido con diez semillas
  (`resultados/semillas_e3/`);
- conjuntos adicionales: descarga, selección, preregistro, adaptador y corridas
  (`src/conjuntos_adicionales.py`, `src/panel_adicional.py`, `src/corridas_adicionales.py`), y
  resultados de ILINet;
- las corridas en GPU de Colab de la familia y de los conjuntos adicionales;
- [Lina: completar].

**Camilo Molina Guerrero** (ramas `camilo/*`, PR #20 a #37):
- estándar, protocolo y análisis de potencia del E3 (`experiments/`);
- modelo original, demostración de la cota de Lipschitz y script de corridas
  (`src/modelo_original.py`, `experiments/lipschitz.md`, `src/original_e3.py`);
- análisis confirmatorio con la regla R3 (`estadistica/ejecutar_e3.py`);
- exportación de los 16 modelos a ONNX, con costo y cuantización (`src/exportar*.py`);
- incertidumbre y Pareto (`estadistica/incertidumbre_e3.py`);
- dashboard (`app.py`, `pages/`, `dashboard/`);
- infraestructura (CI, Docker, licencia, CITATION y referencias);
- fichas, tabla maestra, bloque A y bloque B, y capítulo del E3 en el libro;
- desarrollo, tasa y corrida definitiva del modelo original, y el original en ILINet, corridos en su
  computador;
- revisión de literatura y matriz de novedad (`experiments/novedad.md`);
- despliegue del dashboard en Render y publicación del libro;
- presentación de la sustentación (`presentacion/`).

## Uso de herramientas de inteligencia artificial

**Herramienta.** Claude (Anthropic), en la aplicación Claude Code, la misma que se declaró en los
entregables 1 y 2.

**Lado de Camilo.** En el Entregable 3, la herramienta hizo lo siguiente por encargo de Camilo:
- escribió el código, las pruebas y los documentos de las ramas `camilo/*` (PR #20 a #37), entre
  ellos el modelo original, la demostración, los análisis, el libro, el dashboard y la presentación;
- corrió en su computador las verificaciones, el desarrollo, la tasa y la definitiva del original y el
  original en ILINet, y desplegó el dashboard en Render;
- hizo la búsqueda de literatura en OpenAlex, arXiv y OpenAIRE para la matriz de novedad;
- redactó los correos de coordinación con Lina enviados desde su cuenta.

Las decisiones fueron de Camilo, y quedaron registradas en la conversación con la herramienta y en
los correos:
- mantener Dominick como tercer conjunto adicional, sin excluirlo;
- correr la definitiva del original en su computador y no en el Colab de Lina;
- hacer el análisis R3 con las 10 semillas comunes, como desviación declarada, en lugar de correr las
  semillas 11 y 12 de los rivales;
- correr en su computador solo lo liviano (ILINet) y dejar a Lina M4 y Dominick;
- publicar el libro, desplegar el dashboard desde una rama del repositorio y reservar el DOI en Zenodo
  sin publicarlo hasta que Lina esté de acuerdo.

La herramienta no tomó decisiones de diseño ni de análisis por su cuenta. Las reglas de decisión, como
la de λ, la R3 y la selección en validación, quedaron escritas antes de ver los resultados que
deciden, y lo que se vio antes se declara.

[Camilo: completar qué partes revisó personalmente, línea por línea o en sus resultados, y qué
corrigió de lo que hizo la herramienta.]

**Lado de Lina.** [Lina: describir el uso de herramientas de IA en su parte.]

**Lo que no hizo ninguna herramienta.** [Completar entre los dos; por ejemplo, la elección del
problema, las decisiones registradas en `DECISIONES.md` y la sustentación.]

## Archivo y cita

El repositorio de esta entrega está archivado en Zenodo con el DOI
[10.5281/zenodo.24640997](https://doi.org/10.5281/zenodo.24640997), versión `e3-2026-11-28`, licencia
MIT. Lo creó Camilo el 2026-11-28 como borrador con el DOI reservado, y se publica cuando los dos
autores lo aprueben. Hasta entonces, el enlace del DOI no resuelve. La forma de citarlo está en
`CITATION.cff`.

## Firmas

| Autor | Firma | Fecha |
| --- | --- | --- |
| Lina Margarita Buelvas | | |
| Camilo Molina Guerrero | | |
