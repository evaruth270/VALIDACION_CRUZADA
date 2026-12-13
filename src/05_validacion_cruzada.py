"""Paso 5: K-Fold paso a paso y comparación de tipos de validación cruzada."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (KFold, StratifiedKFold, RepeatedStratifiedKFold,
                                     GroupKFold, LeaveOneOut, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from comun import RESULTADOS, SEMILLA, separar_prueba

X, _, y, _, grupos, _ = separar_prueba()
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

print("--- K-Fold con K=5, a mano ---")
notas = []
kf = KFold(n_splits=5, shuffle=True, random_state=SEMILLA)
for i, (ent, val) in enumerate(kf.split(X), start=1):
    modelo.fit(X.iloc[ent], y.iloc[ent])
    nota = modelo.score(X.iloc[val], y.iloc[val])
    notas.append(nota)
    print(f"Pliegue {i}: entrena {len(ent)}, valida {len(val)}, exactitud {nota:.3f}")
print(f"Promedio: {np.mean(notas):.3f}\n")

metodos = {
    "K-Fold (5)": (KFold(5, shuffle=True, random_state=SEMILLA), None),
    "K-Fold (10)": (KFold(10, shuffle=True, random_state=SEMILLA), None),
    "Estratificado (10)": (StratifiedKFold(10, shuffle=True, random_state=SEMILLA), None),
    "Repetido (10x10)": (RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=SEMILLA), None),
    "Por conglomerado (10)": (GroupKFold(10), grupos),
    "Dejar uno fuera (LOOCV)": (LeaveOneOut(), None),
}
filas = []
for nombre, (cv, g) in metodos.items():
    s = cross_val_score(modelo, X, y, cv=cv, groups=g, scoring="accuracy")
    # En LOOCV cada nota es 0 o 1: su desviación no se compara con las demás
    desv = np.nan if nombre.startswith("Dejar") else s.std()
    filas.append({"método": nombre, "entrenamientos": len(s),
                  "exactitud": s.mean(), "desviación": desv})
tabla = pd.DataFrame(filas).round(4)
print(tabla.to_string(index=False))
tabla.to_csv(RESULTADOS / "tipos_validacion.csv", index=False)
