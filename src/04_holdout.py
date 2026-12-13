"""Paso 4: el problema de evaluar con una sola partición (holdout)."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from comun import RESULTADOS, separar_prueba

X, _, y, _, _, _ = separar_prueba()

arbol = DecisionTreeClassifier(random_state=42).fit(X, y)
print(f"Árbol evaluado con sus mismos datos: {arbol.score(X, y):.3f}  (engañoso)")

notas = []
for semilla in range(100):
    Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.2, stratify=y, random_state=semilla)
    modelo = LogisticRegression(max_iter=1000).fit(Xa, ya)
    notas.append(modelo.score(Xv, yv))

print(f"Holdout 100 veces: mínimo {min(notas):.3f}, máximo {max(notas):.3f}, "
      f"promedio {np.mean(notas):.3f}")
plt.hist(notas, bins=15)
plt.title("El resultado cambia según la partición")
plt.xlabel("Exactitud")
plt.ylabel("Veces")
plt.savefig(RESULTADOS / "holdout.png", dpi=150)
