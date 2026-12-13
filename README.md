# Validación cruzada: pobreza de los hogares de Puno (ENAHO 2024)

**Curso:** Ciencia de Datos
**Estudiante:** Mamani Josec, Eva Ruth (código 200148)

## Problema
¿Con qué método de evaluación podemos confiar en un modelo que identifica hogares pobres en Puno?

## Datos
INEI, ENAHO 2024, módulo 34 (Sumaria).
Variable objetivo: `pobre` (pobre o pobre extremo).
Predictoras: ingreso por persona (log), miembros, perceptores, área rural y selva.
No se usa el gasto del hogar, porque con él se define la pobreza (fuga de datos).

## Reproducción
Requiere Python 3.10 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux o macOS
pip install -r requirements.txt
python src/01_descarga.py
python src/02_limpieza.py
python src/03_exploracion.py
python src/04_holdout.py
python src/05_validacion_cruzada.py
python src/06_comparacion.py
python src/07_modelo_final.py
```

## Limitaciones
- Los modelos no usan los factores de expansión; solo la cifra descriptiva de pobreza.
- Los resultados describen Puno en 2024 y no implican causalidad.

## Resultados
Hogares de Puno: 1123 (898 para validación cruzada y 225 para prueba).

- Pobreza: 34.8 % de los hogares de la muestra y 39.9 % de las personas (ponderado).
- Holdout repetido 100 veces: exactitud entre 0.650 y 0.778.
- Validación cruzada (regresión logística): exactitud entre 0.704 y 0.716 según el método.

| Modelo | Exactitud | F1 | AUC |
|---|---|---|---|
| Regresión logística | 0.712 | 0.518 | 0.763 |
| Bosque aleatorio | 0.720 | 0.572 | 0.752 |
| KNN (k=19) | 0.716 | 0.550 | 0.744 |
| Árbol (profundidad 4) | 0.726 | 0.601 | 0.741 |
| Base (mayoría) | 0.651 | 0.000 | 0.500 |

## Interpretación
La validación cruzada da una estimación más estable que una sola partición.
En la prueba final, la regresión logística obtuvo exactitud 0.70 y AUC 0.715, pero detectó solo el 46 % de los hogares pobres. Su desempeño es moderado.
