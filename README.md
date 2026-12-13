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
(Completar después de ejecutar.)
