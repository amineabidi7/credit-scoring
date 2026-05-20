import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report,roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# chargement
print("Chargement des donneés...")
path = 'data/'
X_train = pd.read_csv(path + 'X_train.csv', dtype=np.float32)
y_train = pd.read_csv(path + 'y_train.csv').values.ravel()
X_test = pd.read_csv(path + 'X_test.csv', dtype=np.float32)
y_test = pd.read_csv(path + 'y_test.csv').values.ravel()

# Entrainement XGBoost
print("\nEntrainement de XGBoost ...")

model_xgb = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=4,
    tree_method='hist',
    random_state=42,
    n_jobs=-1
)

model_xgb.fit(X_train, y_train)

# Sauvgarde
joblib.dump(model_xgb, 'data/modele_xgboost.pkl')
print("Modele XGBoost sauvgardé")

# evaluation
y_prob = model_xgb.predict_proba(X_test)[:, 1]
y_pred = model_xgb.predict(X_test)

print("\n PERFORMANCE XGBOOST")
print(f"ROC_AUC Score : {roc_auc_score(y_test, y_prob):.4f}")
print(classification_report(y_test, y_pred))

# Matrice de confusion
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Greens')
plt.title('Matrice de Confusion XGBoost')
plt.show()

