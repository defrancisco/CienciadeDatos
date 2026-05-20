# Problemática: Un hospital tiene datos históricos de tumores detectados en pacientes (tamaño, textura, radio) y sabe cuáles fueron benignos y cuáles malignos.
# Objetivo: Predecir una etiqueta o categoría discreta (Benigno = 0, Maligno = 1) para los nuevos tumores descubiertos, y así ayudar al diagnóstico médico.


# clasificacion.py
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix

print("--- INICIANDO PROBLEMA DE CLASIFICACIÓN ---")

# 1. Cargar dataset y separar X e y
data = load_breast_cancer()
X = data.data
y = data.target # Son categorías: 0 (Maligno), 1 (Benigno)

# 2. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Entrenar Árbol de Decisión (No necesita escalado)
arbol = DecisionTreeClassifier(max_depth=3, random_state=42)
arbol.fit(X_train, y_train)
pred_arbol = arbol.predict(X_test)

print(f"-> Accuracy del Árbol de Decisión: {accuracy_score(y_test, pred_arbol):.4f}")

# 4. Entrenar KNN (Requiere escalado para funcionar bien)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train_scaled, y_train)
pred_knn = knn.predict(X_test_scaled)

print(f"-> Accuracy del KNN (K=5, Escalado): {accuracy_score(y_test, pred_knn):.4f}")

# 5. Métrica extra: Matriz de Confusión (solo para clasificación)
print("\nMatriz de Confusión del Árbol:")
print(confusion_matrix(y_test, pred_arbol))
print("-------------------------------------------\n")