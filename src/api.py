import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


# 1.- Creamos la aplicación FastAPI
app = FastAPI(
    title="Bank Marketing Prediction API",
    description="API para predecir si un cliente contratará un depósito bancario",
    version="1.0"
)


# 2.- Cargamos el modelo final guardado
model_package = joblib.load("models/best_model.pkl")

pipeline = model_package["pipeline"]
threshold = model_package["threshold"]


# 3.- Definimos cómo queremos recibir los datos del cliente
class ClientData(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    contact: str
    day: int
    month: str
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: str


# 4.- Ruta de prueba
@app.get("/")
def home():
    return {
        "message": "Bank Marketing Prediction API is running"
    }


# 5.- Ruta para hacer predicciones
@app.post("/predict")
def predict(client: ClientData):
    # Convertimos los datos recibidos a diccionario
    client_dict = client.model_dump()

    # Convertimos el diccionario a DataFrame porque el pipeline espera datos en formato tabla
    input_data = pd.DataFrame([client_dict])

    # Calculamos la probabilidad de la clase positiva: 1 = yes
    probability = pipeline.predict_proba(input_data)[:, 1][0]

    # Aplicamos el threshold elegido en MLflow
    prediction = int(probability >= threshold)

    # Convertimos la predicción numérica a texto
    prediction_label = "yes" if prediction == 1 else "no"

    return {
        "prediction": prediction,
        "prediction_label": prediction_label,
        "probability": round(float(probability), 4),
        "threshold": threshold
    }