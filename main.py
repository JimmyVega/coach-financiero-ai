from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
from pathlib import Path

app = FastAPI(
    title="Coach Financiero AI",
    description="API demo de finanzas personales con FastAPI + ML",
    version="1.0"
)

# -------------------------------------------------
# RUTA RAÍZ (evita el Not Found)
# -------------------------------------------------
@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Coach Financiero AI API está corriendo",
        "docs": "/docs"
    }

# -------------------------------------------------
# MODELO ML (módulo adicional TECH)
# -------------------------------------------------
MODEL_PATH = Path("ml/model.pkl")
model = None

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    else:
        model = None

class PredictRequest(BaseModel):
    ingresos: float
    gastos: float
    deuda: float

@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        return {
            "error": "Modelo ML no encontrado. Ejecuta ml/train_model.py"
        }

    X = np.array([[req.ingresos, req.gastos, req.deuda]])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]

    return {
        "riesgo_financiero": "ALTO" if pred == 1 else "BAJO",
        "probabilidad_riesgo": round(float(prob), 2)
    }

# -------------------------------------------------
# CHAT DEMO (luego lo conectamos a GenAI + RAG)
# -------------------------------------------------
class ChatRequest(BaseModel):
    query: str

@app.post("/chat")
def chat(req: ChatRequest):
    return {
        "answer": (
            f"Consulta recibida: '{req.query}'. "
            "Este endpoint será conectado a GenAI + RAG en el siguiente paso."
        )
    }