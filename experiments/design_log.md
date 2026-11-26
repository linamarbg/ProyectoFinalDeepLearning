# Bitácora de diseño del modelo original

Sección 3 de `experiments/protocolo.md`. Aquí se anota cada variante que se corre en el desarrollo:
bloques k1 a k3, semillas 1 a 5, `python src/original_e3.py desarrollo`. Cada entrada lleva qué cambió,
el MAE medio por bloque, la decisión y la fecha, y se anota antes de correr la siguiente variante.
k4 y 2025 no intervienen en ninguna decisión. El tope es de Nd ≤ 10 variantes, y el número real se
declara en el informe.

## Punto de partida (sin corridas todavía)

| # | Variante | Cambio frente a la anterior | MAE k1 | MAE k2 | MAE k3 | Decisión | Fecha |
|---|---|---|---|---|---|---|---|
| 1 | `original` | CNN del E1 (128 unidades, 3 bloques, *dropout* 0,1) con compuerta supervisada, λ = 0,5, tasa 1e-4 | | | | | |
| 2 | `fija` | Ablación: compuerta fija en 0,5 | | | | | |
| 3 | `sin_regimen` | Ablación: λ = 0 (mezcla de Jacobs et al. sin supervisión) | | | | | |

Las variantes 2 y 3 son las ablaciones preregistradas. No eligen el diseño, pero se corren en el mismo
desarrollo para tener la referencia. Si hace falta ajustar λ, las variantes nuevas (por ejemplo,
λ ∈ {0,1; 1}) cuentan dentro del tope.
