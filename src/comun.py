"""Rutas y variables que usan todos los scripts."""
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CRUDOS = RAIZ / "datos" / "crudos"
PROCESADOS = RAIZ / "datos" / "procesados"
RESULTADOS = RAIZ / "resultados"
for carpeta in (CRUDOS, PROCESADOS, RESULTADOS):
    carpeta.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
X_COLS = ["log_ingreso_pc", "miembros", "perceptores", "rural", "selva"]

def cargar():
    df = pd.read_csv(PROCESADOS / "puno_2024.csv")
    return df[X_COLS], df["pobre"], df["conglome"]

def separar_prueba():
    """Aparta 20 % como prueba final. La validación cruzada solo usa el 80 %."""
    from sklearn.model_selection import train_test_split
    X, y, g = cargar()
    return train_test_split(X, y, g, test_size=0.20, stratify=y, random_state=SEMILLA)
