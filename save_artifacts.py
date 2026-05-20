import pandas as pd
import numpy as np
import joblib

# 1. Chargement des données d'entraînement (juste pour avoir les noms des colonnes)
print("Récupération de la structure des données...")
# je charge juste les 5 premières lignes pour aller vite
X_train = pd.read_csv('data/X_train.csv', nrows=5)

# 2. Sauvegarde de la liste des colonnes
cols = X_train.columns.tolist()
joblib.dump(cols, 'data/model_features.pkl')
print(f" Liste des {len(cols)} colonnes sauvegardée.")

# 3. Sauvegarde du seuil optimal (Business Value)
# j ai trouvé 0.27 dans l'étape précédente. je le grave dans le marbre.
threshold = 0.27
joblib.dump(threshold, 'data/model_threshold.pkl')
print(f" Seuil de décision ({threshold}) sauvegardé.")

print("\nPrêt pour le déploiement !")