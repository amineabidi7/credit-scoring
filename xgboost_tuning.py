import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score
import joblib

# --- 1. Chargement  ---
print("Chargement des données...")
path = 'data/'
X_train = pd.read_csv(path + 'X_train.csv', dtype=np.float32)
y_train = pd.read_csv(path + 'y_train.csv').values.ravel()
X_test = pd.read_csv(path + 'X_test.csv', dtype=np.float32)
y_test = pd.read_csv(path + 'y_test.csv').values.ravel()

# Nettoyage de sécurité
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

# --- 2. Définition de la "Grille" de recherche ---
# On donne au modèle une liste de possibilités pour chaque paramètre
param_grid = {
    'n_estimators': [100, 200],          # Nombre d'arbres (Plus = mieux mais plus lent)
    'max_depth': [4, 6, 8],              # Complexité de l'arbre
    'learning_rate': [0.05, 0.1, 0.2],   # Vitesse d'apprentissage
    'subsample': [0.6, 0.8, 1.0],        # % de clients utilisés par arbre (lutte contre le par cœur)
    'colsample_bytree': [0.6, 0.8, 1.0], # % de colonnes utilisées par arbre
    'scale_pos_weight': [4],             # On garde fixe car c'est ton ratio de déséquilibre (80/20)
    'gamma': [0, 0.1, 0.2]               # Min split loss (Régularisation)
}

print("\n--- DÉBUT DU TUNING (Cela va prendre du temps !) ---")
print("Le modèle va tester 10 combinaisons différentes avec validation croisée...")

xgb = XGBClassifier(tree_method='hist', random_state=42, n_jobs=-1)

# RandomizedSearchCV va choisir 10 combinaisons au hasard dans la liste
random_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_grid,
    n_iter=10,              # On teste 10 modèles différents
    scoring='roc_auc',      # On veut maximiser le ROC-AUC
    cv=3,                   # 3 validations par essai (pour être sûr)
    verbose=3,              # Affiche la progression
    random_state=42,
    n_jobs=1                # On laisse XGBoost gérer le parallélisme interne
)

random_search.fit(X_train, y_train)

# --- 3. Résultats ---
print("\n--- MEILLEURS RÉSULTATS ---")
print(f"Meilleurs paramètres trouvés : {random_search.best_params_}")
print(f"Meilleur score ROC-AUC (sur validation) : {random_search.best_score_:.4f}")

# --- 4. Sauvegarde du "Super Modèle" ---
best_model = random_search.best_estimator_
joblib.dump(best_model, 'data/modele_xgboost_opti.pkl')
print("Meilleur modèle sauvegardé sous 'modele_xgboost_opti.pkl'")

# --- 5. Test final sur le jeu de Test ---
y_prob = best_model.predict_proba(X_test)[:, 1]
print(f"ROC-AUC Final sur X_test : {roc_auc_score(y_test, y_prob):.4f}")