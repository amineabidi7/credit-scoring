import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.xgboost
import matplotlib.pyplot as plt
import joblib

# CONFIGURATION MLFLOW
# on donne nom a l'experience
mlflow.set_experiment("Credit_scoring_Project")

def main():
    # chargement des donneés
    print("Chargement des donneés...")
    path = 'data/'
    X_train = pd.read_csv(path + 'X_train.csv', dtype=np.float32)
    y_train = pd.read_csv(path + 'y_train.csv',).values.ravel()
    X_test = pd.read_csv(path + 'X_test.csv', dtype=np.float32)
    y_test = pd.read_csv(path + 'y_test.csv').values.ravel()

    # Nettoyage
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)


    # DEBUT DU RUN MLFLOW
    with mlflow.start_run(run_name="XGBoost_Optimized_Run"):
        # definition des parametres
        params = {
            'n_estimators': 200,
            'max_depth': 8,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 1.0,
            'scale_pos_weight': 4,
            'gamma': 0.2,
            'tree_method': 'hist',
            'random_state': 42,
            'n_jobs': -1
        }
        # je log les parametres pour s'en souvenir
        mlflow.log_params(params)
        print("Parametres loggés dans MLflow")

        # Entrainement
        print("Entrainement du modele...")
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)

        #Predictions
        y_prob = model.predict_proba(X_test)[:, 1]

        # Clacul des Metriques Techniques
        auc_score = roc_auc_score(y_test, y_prob)
        mlflow.log_metric("roc_auc", auc_score)
        print(f"ROC-AUC: {auc_score:.4f}")

        # Calcul du profit (Metric business)
        precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
        # logique de profit
        AVG_LOAN = 15000
        INTEREST = 0.10
        GAIN_TP = AVG_LOAN * INTEREST
        COST_FN = -AVG_LOAN

        # je calcule le profit max possible
        max_profit = -float('inf')
        best_threshold = 0.5

        # Optimisation rapide du seuil pour le log
        thresholds_check = np.linspace(0, 1, 101)
        for t in thresholds_check:
            y_pred_t = (y_prob >= t).astype(int)
            # TP: Vrais Défauts stoppés (Gain = 0 car perte évitée, mais on économise COST_FN)
            # FN: Défauts ratés (Perte = COST_FN)
            # TN: Bons payeurs acceptés (Gain = GAIN_TP)
            # FP: Bons payeurs refusés (Gain = 0, manque à gagner)

            # Note: Pour simplifier le calcul vectorisé :
            # Profit = (TN * GAIN_TP) + (FN * COST_FN)
            # Masques booléens
            tn = ((y_test == 0) & (y_pred_t == 0)).sum()
            fn = ((y_test == 1) & (y_pred_t == 0)).sum()

            profit = (tn * GAIN_TP) + (fn * COST_FN)
            if profit > max_profit:
                max_profit = profit
                best_threshold = t


        mlflow.log_metric("max_profit_usd", max_profit)
        mlflow.log_metric("optimal_threshold", best_threshold)
        print(f"Profit Max: {max_profit/1e6:.2f} M$ (Seuil: {best_threshold:.2f})")

        #  Sauvegarde du Modèle dans MLflow
        # MLflow sauvegarde le modèle ET l'environnement nécessaire (versions de pandas, etc.)
        print("Sauvegarde du modèle dans MLflow...")
        mlflow.xgboost.log_model(model, "model")

        # On sauvegarde aussi les "artifacts" manuels (features, seuil)
        joblib.dump(X_train.columns.tolist(), "features.pkl")
        joblib.dump(best_threshold, "threshold.pkl")
        mlflow.log_artifact("features.pkl")
        mlflow.log_artifact("threshold.pkl")

        print(" Run terminé ! Vérifie l'interface MLflow.")

if __name__ == "__main__":
    main()





