{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "a030f6d1",
   "metadata": {
    "vscode": {
     "languageId": "sql"
    }
   },
   "outputs": [
    {
     "data": {
      "text/plain": [
       "Error: No connection selected."
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "import pandas as pd\n",
    "from sklearn.datasets import load_diabetes\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.tree import DecisionTreeRegressor\n",
    "from sklearn.neighbors import KNeighborsRegressor\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.metrics import mean_squared_error, r2_score\n",
    "\n",
    "print(\"--- INICIANDO PROBLEMA DE REGRESIÓN ---\")\n",
    "\n",
    "# 1. Cargar dataset y separar X e y\n",
    "data = load_diabetes()\n",
    "X = data.data\n",
    "y = data.target # Es un número continuo (progresión de la enfermedad)\n",
    "\n",
    "# 2. Train Test Split\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "# 3. Entrenar Árbol de Decisión para Regresión\n",
    "arbol_reg = DecisionTreeRegressor(max_depth=4, random_state=42)\n",
    "arbol_reg.fit(X_train, y_train)\n",
    "pred_arbol = arbol_reg.predict(X_test)\n",
    "\n",
    "# Métrica de Regresión: Error Cuadrático Medio (MSE) - Mientras más cerca a 0, mejor.\n",
    "mse_arbol = mean_squared_error(y_test, pred_arbol)\n",
    "print(f\"-> MSE del Árbol de Decisión: {mse_arbol:.2f}\")\n",
    "\n",
    "# 4. Entrenar KNN para Regresión\n",
    "# En regresión también escalamos porque KNN sigue midiendo distancias\n",
    "scaler = StandardScaler() \n",
    "X_train_scaled = scaler.fit_transform(X_train)\n",
    "X_test_scaled = scaler.transform(X_test)\n",
    "\n",
    "knn_reg = KNeighborsRegressor(n_neighbors=3)\n",
    "knn_reg.fit(X_train_scaled, y_train)\n",
    "pred_knn = knn_reg.predict(X_test_scaled)\n",
    "\n",
    "mse_knn = mean_squared_error(y_test, pred_knn)\n",
    "print(f\"-> MSE del KNN (K=3, Escalado): {mse_knn:.2f}\")\n",
    "\n",
    "# 5. Métrica extra de Regresión: R2 Score (Qué porcentaje de la varianza explicamos)\n",
    "print(f\"\\nR2 Score KNN: {r2_score(y_test, pred_knn):.4f}\")\n",
    "print(\"-------------------------------------------\\n\")"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
