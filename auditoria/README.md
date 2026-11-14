# Auditoría de fuga (Entregable 2, sección 10)

`auditar_fuga.py` ejecuta las verificaciones de la tabla 10.1 sobre el panel y escribe
`resultados/auditoria_fuga.json` y `.md`. Solo lee fechas y covariables de la prueba; el objetivo
solo se usa en entrenamiento y validación.

```bash
source ~/.venvs/dl-sipsa/bin/activate
python auditoria/auditar_fuga.py          # completa (B = 100)
python auditoria/auditar_fuga.py --rapido # B = 20
```

Resultado de la última corrida: aprueban ocho de nueve. La validación adversarial no aprueba
(AUC 0,99). La intersección de corredores no aplica a una partición cronológica y se declara como
desvío del criterio. Umbrales fijados a priori en el código: R² univariado 0,30, casi duplicados
1 %, AUC adversarial 0,60.
