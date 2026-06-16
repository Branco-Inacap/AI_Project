# Sistema de recomendación de productos usando Machine Learning
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

# 1. Crear datos simulados de productos (Ejemplo base)
data = {
    'product_id': [1, 2, 3, 4, 5],
    'precio': [10.5, 20.0, 15.0, 50.0, 45.5],
    'categoria_cod': [1, 1, 2, 3, 3] # Representación numérica de categorías
}
df = pd.DataFrame(data)

# 2. Entrenar el modelo de Vecinos Más Cercanos (KNN)
X = df[['precio', 'categoria_cod']]
model = NearestNeighbors(n_neighbors=2, algorithm='auto').fit(X)

# 3. Generar una recomendación para un nuevo producto
# Supongamos un producto de precio 18.0 y categoría 1
nuevo_producto = np.array([[18.0, 1]])
distances, indices = model.kneighbors(nuevo_producto)

print("Productos recomendados (IDs):")
for index in indices[0]:
   print(df.iloc[index]['product_id'])