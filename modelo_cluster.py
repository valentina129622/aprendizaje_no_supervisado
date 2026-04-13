import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# Cargar datos
df = pd.read_csv("datos_transporte_cluster.csv")

# Convertir ruta a número
le = LabelEncoder()
df['ruta'] = le.fit_transform(df['ruta'])

# Variables
X = df[['hora', 'temperatura', 'flujo_personas', 'ruta']]

# Crear modelo KMeans
modelo = KMeans(n_clusters=3, random_state=0)

# Entrenar modelo
modelo.fit(X)

# Obtener clusters
df['cluster'] = modelo.labels_

print(df)

# Graficar
plt.scatter(df['hora'], df['flujo_personas'], c=df['cluster'])
plt.xlabel("Hora")
plt.ylabel("Flujo de personas")
plt.title("Clusters de transporte")
plt.show()