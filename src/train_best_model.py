# Librerías
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier


# 1.- Cargar el dataset completo
df = pd.read_csv("data/raw/bank-full.csv", sep=";")


# 2.- Convertir variable objetivo
df["y"] = df["y"].map({"no": 0, "yes": 1})


# 3.- Separar X e y
X = df.drop(columns="y")
y = df["y"]


# 4.- Columnas numéricas y categóricas
numeric_features = [
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous"
]

categorical_features = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome"
]


# 5.- Preprocesamiento
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
    ]
)


# 6.- Mejor modelo seleccionado en MLflow
best_model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.05,
    max_leaf_nodes=31,
    random_state=42
)


# 7.- Pipeline completo: preprocesamiento + modelo
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", best_model)
    ]
)


# 8.- Entrenamos el modelo final con todo el dataset
pipeline.fit(X, y)


# 9.- Threshold elegido según MLflow
threshold = 0.3


# 10.- Guardamos modelo final y metadatos
model_package = {
    "pipeline": pipeline,
    "threshold": threshold,
    "model_name": "HistGradientBoostingClassifier",
    "model_params": {
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "random_state": 42
    },
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}


# 11.- Crear carpeta models si no existe
os.makedirs("models", exist_ok=True)


# 12.- Guardar modelo final
joblib.dump(model_package, "models/best_model.pkl")

print("Modelo final guardado en models/best_model.pkl")
print(f"Threshold guardado: {threshold}")