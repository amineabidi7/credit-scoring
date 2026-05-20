import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap

# --- 1. Chargement optimisé ---
print("Chargement des données en mode 'light'...")
X_train = pd.read_csv('X_train.csv', dtype=np.float32)
y_train = pd.read_csv('y_train.csv').values.ravel()

X_test = pd.read_csv('X_test.csv', dtype=np.float32)
y_test = pd.read_csv('y_test.csv').values.ravel()

# Sécurité supplémentaire : On s'assure qu'il n'y a pas d'infinis ou de NaN
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

print(f"RAM utilisée par X_train : {X_train.memory_usage(deep=True).sum() / 1e9:.2f} GB")

# --- 2. Mise à l'échelle
print("Standardisation des données en cours...")
scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 3. Entraînement ---
print("Entraînement du modèle (avec données standardisées)...")


model = LogisticRegression(class_weight='balanced', solver='sag', C=0.1, max_iter=1000)

model.fit(X_train_scaled, y_train)
print("Modèle entraîné avec succès !")
# Sauvgarde du modele
joblib.dump(model, 'modele_logistique.pkl')
print("Modele sauvgardé")

# --- 4. Prédictions ---
print("Calcul des scores...")
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# --- 5. Résultats ---
print("\n--- RAPPORT AMÉLIORÉ ---")
print(classification_report(y_test, y_pred))
print(f"Nouveau ROC-AUC Score : {roc_auc_score(y_test, y_prob):.4f}")

# Matrice de Confusion
plt.figure(figsize=(6, 4))
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Matrice de Confusion (Standardisée)')
plt.ylabel('Réel')
plt.xlabel('Prédit')
plt.show()

# Interpretabilite avec SHAP
print("/n DEBUT DE L'ANALYSE SHAP")
# echantillon de 1000 meme reultat si sur tout le monde
X_sample = X_test_scaled[:1000]

# Explainer: pour les modeles lineares il prend le model et les donnees d' entrainement pour comprendre la normale
explainer = shap.LinearExplainer(model, X_train_scaled, feature_perturbation="interventional")

# calcul des valeurs SHAP
shap_values = explainer.shap_values(X_sample)

# visualisation globale
print("Affichage du graphique (Summary Plot)")
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_sample, feature_names=X_train.columns, show=False)
plt.title("impact des variables sur le risque de defaut", fontsize=16)
plt.show()

print("Analyse SHAP termineé !")
