import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import joblib

# chargement des donneés
print("Chargement des donneés et du modele...")
path = 'data/'
X_test = pd.read_csv(path + 'X_test.csv', dtype=np.float32)
y_test = pd.read_csv(path + 'y_test.csv').values.ravel()
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

model = joblib.load('data/modele_xgboost_opti.pkl')
y_prob = model.predict_proba(X_test)[:, 1]

# Hypothèses Bancaires (selon le cas)
AVG_LOAN = 15000   #Montant moyen d'un pret
INTEREST_RATE = 0.10  # Taux d'interet moyen
LOSS_GIVEN_DEFAULT = 1.0 # on perd tout en cas de default

# gain si le client rembourse (vrai negatif) = Interet gagnes
GAIN_TP = AVG_LOAN * INTEREST_RATE
# perte si le client fait default (Faux Négatif) = Capital perdu
COST_FN = -AVG_LOAN * LOSS_GIVEN_DEFAULT
# Manque a gagner si on refuse un bon client (Faux Positif)
COST_FP = -GAIN_TP
# gain si on refuse un mauvais client (Vrai Positif) = 0 (On a évité la perte)
GAIN_TN = 0

print(f"\n--- HYPOTHESES ---")
print(f"Gain sur un bon pret : +{GAIN_TP} $")
print(f"Perte sur un defaut : {COST_FN} $")

# Simulation sur tous les seuils
thresholds = np.linspace(0, 1, 101) # on teste 0.00, ..., 1.00
profits = []

for t in thresholds:
    y_pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Dans notre modèle : 1 = Défaut, 0 = Payeur
    # Donc :
    # TN (0 prédit 0) = Bon client accepté -> GAIN
    # FN (1 prédit 0) = Défaut non détecté -> PERTE CATASTROPHIQUE
    # FP (0 prédit 1) = Bon client refusé -> MANQUE A GAGNER
    # TP (1 prédit 1) = Défaut bloqué -> 0 (Ouf !)

    total_profit = (tn * GAIN_TP) + (fn * COST_FN) # On ne compte pas les FP comme perte comptable directe, mais comme opportunité manquée.
    # Alternative comptable stricte : Profit = (Somme des intérêts perçus) - (Somme des capitaux perdus)

    profits.append(total_profit)

# Resultats
best_idx = np.argmax(profits)
best_threshold_profit = thresholds[best_idx]
max_profit = profits[best_idx]

print(f"\n--- RÉSULTAT FINAL ---")
print(f"Seuil Optimal pour le PROFIT : {best_threshold_profit:.2f}")
print(f"Profit Total estimé sur le Test Set : {max_profit/1e6:.2f} Millions $")

# Comparaison avec le seuil standard 0.50
idx_50 = np.searchsorted(thresholds, 0.50)
profit_50 = profits[idx_50]
print(f"Profit avec seuil standard (0.50) : {profit_50/1e6:.2f} Millions $")

gain_final = max_profit - profit_50
print(f"--> Gain net avec optimisation : {gain_final/1e6:.2f} Millions $")

# --- 5. Graphique ---
plt.figure(figsize=(10, 6))
plt.plot(thresholds, [p/1e6 for p in profits], label='Profit Net (M$)', color='green')
plt.axvline(x=best_threshold_profit, color='red', linestyle='--', label=f'Max Profit ({best_threshold_profit:.2f})')
plt.axhline(y=0, color='black', linewidth=0.5)
plt.title('Rentabilité de la banque en fonction du seuil de risque')
plt.xlabel('Seuil de probabilité de défaut')
plt.ylabel('Profit Net (Millions $)')
plt.legend()
plt.grid(True)
plt.show()
