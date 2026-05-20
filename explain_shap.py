import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# --- 1. Chargement des données (Obligatoire pour SHAP) ---
print("Chargement des données pour l'analyse...")
# On charge en float32 pour la rapidité
X_train = pd.read_csv('X_train.csv', dtype=np.float32)
X_test = pd.read_csv('X_test.csv', dtype=np.float32)

# Nettoyage rapide (comme dans le training)
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

# --- 2. Standardisation (Obligatoire pour que les données soient au même format que le modèle) ---
print("Standardisation...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 3. Chargement du Modèle Enregistré (On saute l'entraînement !) ---
print("Chargement du modèle pré-entraîné...")
model = joblib.load('modele_logistique.pkl')
print("Modèle chargé !")

# --- 4. Analyse SHAP (Avec la correction) ---
print("Calcul de SHAP en cours...")

# On prend un échantillon de 1000 personnes
X_sample = X_test_scaled[:1000]


explainer = shap.LinearExplainer(model, X_train_scaled, feature_perturbation="interventional")
shap_values = explainer.shap_values(X_sample)

# Visualisation
print("Affichage du graphique...")
plt.figure(figsize=(10, 8))
# On utilise X_train.columns pour ravoir les vrais noms des variables
shap.summary_plot(shap_values, X_sample, feature_names=X_train.columns)