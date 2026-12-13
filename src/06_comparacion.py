"""Paso 6: usar la validación cruzada para elegir hiperparámetros y modelo."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from comun import RESULTADOS, SEMILLA, separar_prueba

X, _, y, _, _, _ = separar_prueba()
cv = StratifiedKFold(10, shuffle=True, random_state=SEMILLA)

# A) ¿Cuántos vecinos (k) usar en KNN?
ks = list(range(1, 52, 2))
ent, val = [], []
for k in ks:
    r = cross_validate(make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
                       X, y, cv=cv, return_train_score=True)
    ent.append(1 - r["train_score"].mean())
    val.append(1 - r["test_score"].mean())
mejor_k = ks[val.index(min(val))]
print("Mejor k según validación cruzada:", mejor_k)
plt.plot(ks, ent, label="Error de entrenamiento")
plt.plot(ks, val, label="Error de validación cruzada")
plt.axvline(mejor_k, linestyle="--", color="gray")
plt.xlabel("k (vecinos)")
plt.ylabel("Error")
plt.legend()
plt.savefig(RESULTADOS / "knn_k.png", dpi=150)

# B) Comparar modelos con los mismos pliegues
modelos = {
    "Base (siempre la mayoría)": DummyClassifier(),
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    f"KNN (k={mejor_k})": make_pipeline(StandardScaler(), KNeighborsClassifier(mejor_k)),
    "Árbol (profundidad 4)": DecisionTreeClassifier(max_depth=4, random_state=SEMILLA),
    "Bosque aleatorio": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               random_state=SEMILLA),
}
filas = []
for nombre, m in modelos.items():
    r = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"])
    filas.append({"modelo": nombre,
                  "exactitud": r["test_accuracy"].mean(),
                  "F1": r["test_f1"].mean(),
                  "AUC": r["test_roc_auc"].mean(),
                  "desv_AUC": r["test_roc_auc"].std()})
tabla = pd.DataFrame(filas).sort_values("AUC", ascending=False).round(3)
print(tabla.to_string(index=False))
tabla.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False)
