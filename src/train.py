#Librerias:
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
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
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import os

mlflow.set_experiment("Bank_Marketing_Experiments")

#1- Cargar el dataset y comprobar que lo lee correctamente
df = pd.read_csv('data/raw/bank-full.csv', sep = ';')
   #print(df.head())
   #print(df.shape)

#2.- Convertimos la variable objetivo (y) en 0: 'no' //  1:'yes'
df["y"] = df["y"].map({"no": 0, "yes": 1})
   #print(df['y'].value_counts())

#3.- Separamos las 'x' e 'y'.
X = df.drop( columns = 'y')
y = df['y']
   #print(f'X:\n {X}')
   #print(f'Y:\n{y}')

#4.- Separamos entre variables numéricas y variables categóricas
numeric_features = ['age', 'balance','day','duration','campaign','pdays','previous']
categorical_features = ['job','marital','education','default','housing','loan','contact','month','poutcome']
   #print(numeric_features)
   #print(categorical_features)

#5.- Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)
   #print(f'Tamaño X_train : {X_train.shape}')
   #print(f'Tamaño X_test: {X_test.shape}')
   #print(f'Tamaño y_train: {y_train.shape}')
   #print(f'Tamaño y_test : {y_test.shape}')

#6.- Preprocesamiento. Standard Scaler y OneHotEncoding
preprocesor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_train_processed = preprocesor.fit_transform(X_train)

# Obtenemos los nombres de las columnas después del preprocesado
feature_names = preprocesor.get_feature_names_out()

# Convertimos la matriz transformada a DataFrame para poder verla mejor
X_train_processed_df = pd.DataFrame(
    X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed,
    columns=feature_names,
    index=X_train.index)

   #print(X_train_processed_df.head())
   #print(X_train_processed_df.shape)

#7.- Creamos el modelo baseline
model = LogisticRegression(max_iter = 1000, class_weight='balanced')

#8.- Creamos el pipeline: preprocesamiento + modelo
pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocesor),
        ('model', model)])

#9.- Iniciamos una ejecución de MLflow para registrar este experimento
with mlflow.start_run(run_name="Logistic_Regression_Balanced"):

    # Entrenamos el pipeline con los datos originales de entrenamiento
    pipeline.fit(X_train, y_train)

    # Hacemos predicciones sobre los datos originales de test
    y_pred = pipeline.predict(X_test)

    # Obtenemos la probabilidad de la clase positiva: 1 = yes
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Calculamos métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

        # Calculamos los puntos de la curva ROC
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    # Creamos la carpeta donde guardaremos gráficos temporales
    os.makedirs("artifacts", exist_ok=True)

    # Dibujamos la curva ROC
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Modelo aleatorio")

    plt.title("Curva ROC - Logistic Regression Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    # Guardamos el gráfico como imagen
    roc_curve_path = "artifacts/roc_curve_logistic_balanced.png"
    plt.savefig(roc_curve_path)
    plt.close()

    # Registramos la imagen en MLflow
    mlflow.log_artifact(roc_curve_path, artifact_path="plots")

    # Registramos parámetros en MLflow
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("max_iter", 1000)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("use_duration", True)

    # Registramos métricas en MLflow
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", roc_auc)

    # Guardamos el pipeline completo en MLflow
    mlflow.sklearn.log_model(pipeline, "model")

    # Mostramos resultados por terminal
    print("\nMétricas del modelo baseline:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")

    print("\nMatriz de confusión:")
    print(confusion_matrix(y_test, y_pred))

    print("\nReporte de clasificación:")
    print(classification_report(y_test, y_pred))