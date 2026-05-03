#1- Cargar el dataset y comprobar que lo lee correctamente
import pandas as pd

df = pd.read_csv('data/raw/bank-full.csv', sep = ';')
   #print(df.head())
   #print(df.shape)

#2.- Convertimos la variable objetivo (y) en 0: 'no' //  1:'yes'
df['y'] = df['y'].replace({'no': 0, 'yes': 1})
   #print(df['y'].value_counts())

#3.- Separamos las 'x' e 'y'.
X = df.drop( columns = 'y')
y = df['y']
   #print(f'X:\n {X}')
   #print(f'Y:\n{y}')

#4.- Separamos entre variables numéricas y variables categóricas
numeric_features = X[['age', 'balance','day','duration','campaign','pdays','previous']]
categorical_features = X[['job','marital','education','default','housing','loan','contact','month','poutcome']]

