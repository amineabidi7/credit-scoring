import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, confusion_matrix
import joblib

# chargement des donneés
print("Chargement des donneés...")
path = 'data/'
# toujours en float32 pour la memoire
X_test = pd.read_csv(path + 'X_test.csv', dtype=np.float32)
y_test = pd.read_csv(path + 'y_test.csv').values.ravel()

# Nettoyage de securité
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

# Chargement du model optimisé
print("chargement du model optimisé...")
model = joblib.load('data/modele_xgboost_opti.pkl')

# calcul des probabiltés
print("calcul des scores de risque...")
# probabilté d'etre en default
y_prob = model.predict_proba(X_test)[:, 1]

# Recherche du meilleur seuil F1
print("\nRecherche du seuil optimal mathématique...")
precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

# Le F1-score combine Précision et rappel. on cherche a le maximiser
f1_scores = 2 * (precision * recall) / (precision + recall)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Meilleur Seuil trouvé : {best_threshold:.4f}")
print(f"Score F1 correspondant : {f1_scores[best_idx]:.4f}")

# Simulation des Scénarios
def rapport_business(seuil, nom):
    # On transforme les probas en 0 ou 1 selon le seuil choisi
    y_pred_custom = (y_prob >= seuil).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom).ravel()

    recall = tp / (tp + fn)   # capacité a stopper les fraudes
    prec = tp / (tp + fp)     # capacité a ne pas refuser pour rien

    print(f"\n  ---SCENARIO : {nom} (seuil {seuil:.2f})---")
    print(f"Défauts détectés (Recall) : {recall:.2%} ({tp} dossiers stoppés)")
    print(f"Défauts ratés (Faux Négatifs) : {fn} <-- CE QUE LA BANQUE PERD")
    print(f"Clients honnetes refusés (Faux Posotifs) : {fp} <-- MANQUE A GAGNER")

# Comparaison
rapport_business(0.5, "Standard")
rapport_business(best_threshold, "Optimisé F1")
rapport_business(0.4, "Prudent")

# --- 6. Visualisation ---
plt.figure(figsize=(10, 6))
plt.plot(recall, precision, label='Courbe Précision-Rappel')
plt.scatter(recall[best_idx], precision[best_idx], color='red', s=100, label=f'Optimal ({best_threshold:.2f})')
plt.title('Compromis Précision vs Rappel')
plt.xlabel('Rappel (Part des défauts trouvés)')
plt.ylabel('Précision (Fiabilité des alertes)')
plt.legend()
plt.grid(True)
plt.show()