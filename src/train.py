# Librerías
import os

import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)


# Experimento general de MLflow
mlflow.set_experiment("Bank_Marketing_Experiments")


# 1.- Cargar el dataset
df = pd.read_csv("data/raw/bank-full.csv", sep=";")


# 2.- Convertimos la variable objetivo:
# no  -> 0
# yes -> 1
df["y"] = df["y"].map({"no": 0, "yes": 1})


# 3.- Separamos X e y
X = df.drop(columns="y")
y = df["y"]


# 4.- Separamos entre variables numéricas y variables categóricas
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


# 5.- Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6.- Preprocesamiento: StandardScaler + OneHotEncoder
# sparse_output=False hace que el resultado sea una matriz normal.
# Esto evita problemas con modelos que no aceptan matrices sparse.
preprocesor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
    ]
)


# 7.- Función para entrenar y registrar un experimento en MLflow
def run_experiment(run_name, model, model_params, roc_curve_path, plot_title, threshold=0.5):
    """
    Esta función:
    1. Crea un pipeline con preprocesamiento + modelo.
    2. Entrena el modelo.
    3. Calcula métricas.
    4. Guarda la curva ROC.
    5. Registra parámetros, métricas, curva ROC y modelo en MLflow.
    """

    # Creamos el pipeline: preprocesamiento + modelo
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocesor),
            ("model", model)
        ]
    )

    # Iniciamos una ejecución de MLflow
    with mlflow.start_run(run_name=run_name):

        # Entrenamos el pipeline con los datos originales de entrenamiento
        pipeline.fit(X_train, y_train)

        # Obtenemos la probabilidad de la clase positiva: 1 = yes
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        # Convertimos probabilidades en predicciones usando un umbral
        y_pred = (y_proba >= threshold).astype(int)

        # Calculamos métricas
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_proba)

        # Calculamos los puntos de la curva ROC
        fpr, tpr, thresholds = roc_curve(y_test, y_proba)

        # Creamos la carpeta donde guardaremos gráficos temporales
        os.makedirs("artifacts", exist_ok=True)

        # Dibujamos la curva ROC
        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--", label="Modelo aleatorio")
        plt.title(plot_title)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()

        # Guardamos el gráfico como imagen
        plt.savefig(roc_curve_path)
        plt.close()

        # Registramos parámetros generales en MLflow
        mlflow.log_param("run_name", run_name)
        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("use_duration", True)

        # Registramos parámetros específicos del modelo
        for param_name, param_value in model_params.items():
            mlflow.log_param(param_name, param_value)

        # Registramos métricas en MLflow
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        # Registramos la curva ROC como artefacto
        mlflow.log_artifact(roc_curve_path, artifact_path="plots")

        # Guardamos el pipeline completo en MLflow
        mlflow.sklearn.log_model(pipeline, name="model")

        # Mostramos resultados por terminal
        print("\n========================================")
        print(f"Resultados del experimento: {run_name}")
        print("========================================")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(f"ROC AUC:   {roc_auc:.4f}")

        print("\nMatriz de confusión:")
        print(confusion_matrix(y_test, y_pred))

        print("\nReporte de clasificación:")
        print(classification_report(y_test, y_pred, zero_division=0))


# 8.- Lista de experimentos
experiments = [
    {
        "run_name": "Logistic_Regression_Baseline",
        "model": LogisticRegression(
            max_iter=1000
        ),
        "params": {
            "max_iter": 1000,
            "class_weight": "None"
        },
        "roc_curve_path": "artifacts/roc_curve_logistic_regression_baseline.png",
        "plot_title": "Curva ROC - Logistic Regression Baseline",
        "threshold": 0.5
    },
    {
        "run_name": "Logistic_Regression_Balanced",
        "model": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "params": {
            "max_iter": 1000,
            "class_weight": "balanced"
        },
        "roc_curve_path": "artifacts/roc_curve_logistic_regression_balanced.png",
        "plot_title": "Curva ROC - Logistic Regression Balanced",
        "threshold": 0.5
    },
    {
        "run_name": "Random_Forest_Baseline",
        "model": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight=None,
            n_jobs=-1
        ),
        "params": {
            "n_estimators": 100,
            "max_depth": 10,
            "class_weight": "None",
            "n_jobs": -1
        },
        "roc_curve_path": "artifacts/roc_curve_random_forest_baseline.png",
        "plot_title": "Curva ROC - Random Forest Baseline",
        "threshold": 0.5
    },
    {
        "run_name": "Random_Forest_Balanced",
        "model": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),
        "params": {
            "n_estimators": 100,
            "max_depth": 10,
            "class_weight": "balanced",
            "n_jobs": -1
        },
        "roc_curve_path": "artifacts/roc_curve_random_forest_balanced.png",
        "plot_title": "Curva ROC - Random Forest Balanced",
        "threshold": 0.5
    },
    {
        "run_name": "Random_Forest_200_Depth_15_Balanced",
        "model": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),
        "params": {
            "n_estimators": 200,
            "max_depth": 15,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "n_jobs": -1
        },
        "roc_curve_path": "artifacts/roc_curve_random_forest_200_depth_15_balanced.png",
        "plot_title": "Curva ROC - Random Forest 200 Depth 15 Balanced",
        "threshold": 0.5
    },
    {
        "run_name": "Random_Forest_300_Depth_20_Balanced",
        "model": RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=3,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),
        "params": {
            "n_estimators": 300,
            "max_depth": 20,
            "min_samples_leaf": 3,
            "class_weight": "balanced",
            "n_jobs": -1
        },
        "roc_curve_path": "artifacts/roc_curve_random_forest_300_depth_20_balanced.png",
        "plot_title": "Curva ROC - Random Forest 300 Depth 20 Balanced",
        "threshold": 0.5
    },
    {
        "run_name": "Gradient_Boosting_Baseline",
        "model": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ),
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3
        },
        "roc_curve_path": "artifacts/roc_curve_gradient_boosting_baseline.png",
        "plot_title": "Curva ROC - Gradient Boosting Baseline",
        "threshold": 0.5
    },
    {
        "run_name": "Gradient_Boosting_200_LR_005",
        "model": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3
        },
        "roc_curve_path": "artifacts/roc_curve_gradient_boosting_200_lr_005.png",
        "plot_title": "Curva ROC - Gradient Boosting 200 LR 0.05",
        "threshold": 0.5
    },
    {
        "run_name": "Hist_Gradient_Boosting",
        "model": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42
        ),
        "params": {
            "max_iter": 200,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31
        },
        "roc_curve_path": "artifacts/roc_curve_hist_gradient_boosting.png",
        "plot_title": "Curva ROC - Hist Gradient Boosting",
        "threshold": 0.5
    },
    {
        "run_name": "Hist_Gradient_Boosting_Threshold_040",
        "model": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42
        ),
        "params": {
            "max_iter": 200,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31
        },
        "roc_curve_path": "artifacts/roc_curve_hist_gradient_boosting_threshold_040.png",
        "plot_title": "Curva ROC - Hist Gradient Boosting Threshold 0.40",
        "threshold": 0.4
    },
    {
        "run_name": "Hist_Gradient_Boosting_Threshold_030",
        "model": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42
        ),
        "params": {
            "max_iter": 200,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31
        },
        "roc_curve_path": "artifacts/roc_curve_hist_gradient_boosting_threshold_030.png",
        "plot_title": "Curva ROC - Hist Gradient Boosting Threshold 0.30",
        "threshold": 0.3
    },
]


# 9.- Ejecutamos todos los experimentos
for experiment in experiments:
    run_experiment(
        run_name=experiment["run_name"],
        model=experiment["model"],
        model_params=experiment["params"],
        roc_curve_path=experiment["roc_curve_path"],
        plot_title=experiment["plot_title"],
        threshold=experiment["threshold"]
    )