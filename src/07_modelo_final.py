"""Paso 7: evalúa UNA sola vez el modelo elegido en los datos apartados."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from comun import RESULTADOS, X_COLS, separar_prueba

# Elegimos la regresión logística por ser simple e interpretable.
# Revisa resultados/comparacion_modelos.csv para justificarlo (o cambiarlo).
Xa, Xp, ya, yp, _, _ = separar_prueba()
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xa, ya)

pred = modelo.predict(Xp)
print(classification_report(yp, pred, target_names=["No pobre", "Pobre"]))
print(f"AUC en prueba: {roc_auc_score(yp, modelo.predict_proba(Xp)[:, 1]):.3f}")
print(pd.Series(modelo[-1].coef_[0], index=X_COLS).round(2))

ConfusionMatrixDisplay.from_predictions(yp, pred, display_labels=["No pobre", "Pobre"])
plt.savefig(RESULTADOS / "matriz_confusion.png", dpi=150)
