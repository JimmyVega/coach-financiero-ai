import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib
from pathlib import Path

# Datos sintéticos demo
# columnas: ingresos, gastos, deuda
X = np.array([
    [1200000, 700000, 100000],
    [1200000, 1100000, 500000],
    [800000, 750000, 300000],
    [2000000, 900000, 0],
    [600000, 650000, 400000],
    [1500000, 800000, 200000],
    [900000, 950000, 600000],
])

# 0 = riesgo bajo | 1 = riesgo alto
y = np.array([0, 1, 1, 0, 1, 0, 1])

model = LogisticRegression()
model.fit(X, y)

Path("ml").mkdir(exist_ok=True)
joblib.dump(model, "ml/model.pkl")

print("✅ Modelo ML generado correctamente en ml/model.pkl")