import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from fairlearn.metrics import MetricFrame
from fairlearn.metrics import selection_rate, false_positive_rate, count
from sklearn.metrics import accuracy_score

# --- 1. Chargement ---
print("Chargement des données et du modèle...")
path = 'data/'
# je charge X_test
X_test = pd.read_csv(path + 'X_test.csv', dtype=np.float32)
# je charge y_test (les vraies réponses)
y_test = pd.read_csv(path + 'y_test.csv').values.ravel()

# Nettoyage de sécurité
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

# Chargement du cerveau (Modèle) et de la règle (Seuil)
model = joblib.load('data/modele_xgboost_opti.pkl')
threshold = joblib.load('data/model_threshold.pkl')
print(f"Modèle chargé. Seuil de décision utilisé : {threshold}")

# --- 2. Reconstitution du Groupe Sensible ---
# Le modèle voit "home_ownership_RENT = 1", mais pour l'audit, on veut une colonne "Statut" avec écrit "RENT".
print("Reconstitution des profils (Propriétaire vs Locataire)...")

#  les colonnes qui parlent de propriété
home_cols = [c for c in X_test.columns if 'home_ownership' in c]

# Astuce pandas :  quelle colonne a un "1" et je prend son nom
# idxmax donne le nom de la colonne active
X_test['Sensitive_Status'] = X_test[home_cols].idxmax(axis=1)
#  le nom (ex: "home_ownership_RENT" devient "RENT")
X_test['Sensitive_Status'] = X_test['Sensitive_Status'].apply(lambda x: x.replace('home_ownership_', ''))

#  filtrage pour ne garder que les 3 gros groupes (ignorer les 'OTHER' ou 'NONE' qui sont rares)
main_groups = ['MORTGAGE', 'RENT', 'OWN']
mask = X_test['Sensitive_Status'].isin(main_groups)
X_test_filtered = X_test[mask]
y_test_filtered = y_test[mask]

print("\nRépartition des clients testés :")
print(X_test_filtered['Sensitive_Status'].value_counts())

# --- 3. Prédictions ---
# enlèver la colonne 'Sensitive_Status' car le modèle ne la connait pas sous cette forme
X_for_pred = X_test_filtered.drop(columns=['Sensitive_Status'])
y_prob = model.predict_proba(X_for_pred)[:, 1]

#  appliquer le seuil optimisé (0.27)
y_pred = (y_prob >= threshold).astype(int)

# --- 4. Analyse d'Équité (The Fairness Check) ---
#  définir ce qu'on veut mesurer
metrics = {
    'Taux de Rejet (Selection Rate)': selection_rate,
    'Taux d\'Erreur sur les Honnêtes (FPR)': false_positive_rate, # Très important !
    'Nombre de clients': count
}

# MetricFrame calcule tout ça par groupe
grouped_metric = MetricFrame(
    metrics=metrics,
    y_true=y_test_filtered,
    y_pred=y_pred,
    sensitive_features=X_test_filtered['Sensitive_Status']
)

print("\n--- RÉSULTATS DÉTAILLÉS PAR GROUPE ---")
print(grouped_metric.by_group)

# --- 5. Visualisation ---
#  préparer le graphique
results = grouped_metric.by_group[['Taux de Rejet (Selection Rate)', 'Taux d\'Erreur sur les Honnêtes (FPR)']]

results.plot(
    kind='bar',
    figsize=(12, 6),
    color=['#3498db', '#e74c3c'], # Bleu et Rouge
    edgecolor='black'
)

plt.title("Audit d'Équité : Le modèle est-il plus sévère avec les Locataires ?", fontsize=14)
plt.ylabel("Pourcentage")
plt.xlabel("Statut Résidentiel")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(loc='upper right')

print("\nAffichage du graphique...")
plt.show()