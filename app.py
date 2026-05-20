import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import mlflow

# --- CONFIGURATION ---
st.set_page_config(page_title="BankRisk AI Pro", page_icon="🏦", layout="wide")

# --- CHARGEMENT ---
@st.cache_resource
def load_data():
    #  chargement du modèle et des infos
    model = joblib.load('data/modele_xgboost_opti.pkl')
    features = joblib.load('data/model_features.pkl')
    threshold = joblib.load('data/model_threshold.pkl')
    return model, features, threshold

model, features, threshold = load_data()

# --- SIDEBAR (Saisie Conseiller) ---
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/8/89/Go-home.svg", width=50)
st.sidebar.title("Dossier Client")

def user_input():
    st.sidebar.subheader("Profil Financier")
    loan_amnt = st.sidebar.number_input("Montant demandé ($)", 1000, 50000, 15000)
    annual_inc = st.sidebar.number_input("Revenu Annuel ($)", 10000, 300000, 60000)
    term = st.sidebar.radio("Durée", [36, 60], index=0)
    int_rate = st.sidebar.slider("Taux d'intérêt (%)", 5.0, 30.0, 12.0)
    dti = st.sidebar.slider("Ratio Dette/Revenu", 0.0, 50.0, 15.0)

    st.sidebar.subheader("Profil Personnel")
    grade = st.sidebar.selectbox("Note Interne", ['A', 'B', 'C', 'D', 'E', 'F', 'G'], index=1)
    home = st.sidebar.selectbox("Propriété", ['MORTGAGE', 'RENT', 'OWN'], index=1) # RENT par défaut

    return {
        'loan_amnt': loan_amnt, 'annual_inc': annual_inc, 'term': term,
        'int_rate': int_rate, 'dti': dti, 'grade': grade, 'home_ownership': home
    }

input_data = user_input()

# --- PRÉPARATION DES DONNÉES (Le Pipeline) ---
def preprocess(data, feature_list):
    # Création d'un dataframe vide avec les 800 colonnes à 0
    df = pd.DataFrame(0, index=[0], columns=feature_list)

    # Remplissage des variables numériques
    df['loan_amnt'] = data['loan_amnt']
    df['annual_inc'] = data['annual_inc']
    df['int_rate'] = data['int_rate']
    df['dti'] = data['dti']

    # Encodage One-Hot manuel (comme lors du training)
    # Term
    if f"term_ {data['term']} months" in df.columns:
        df[f"term_ {data['term']} months"] = 1

    # Grade
    if f"grade_{data['grade']}" in df.columns:
        df[f"grade_{data['grade']}"] = 1

    # Home Ownership
    if f"home_ownership_{data['home_ownership']}" in df.columns:
        df[f"home_ownership_{data['home_ownership']}"] = 1

    return df

X_client = preprocess(input_data, features)

# --- INTERFACE PRINCIPALE ---
st.title(" Dashboard de Décision Crédit (IA)")
st.markdown("---")

col_left, col_right = st.columns([1, 2])

# --- LOGIQUE DE PRÉDICTION ---
if st.sidebar.button("CALCULER LE RISQUE", type="primary"):

    # 1. Prédiction
    proba = model.predict_proba(X_client)[0][1]
    decision = "REFUSÉ" if proba >= threshold else "ACCORDÉ"

    # 2. Affichage Gauche (Résultat)
    with col_left:
        st.subheader("Verdict de l'IA")

        if decision == "ACCORDÉ":
            st.success(f" CRÉDIT {decision}")
        else:
            st.error(f" CRÉDIT {decision}")

        st.metric("Score de Risque", f"{proba:.1%}", delta=f"Seuil Max: {threshold:.1%}", delta_color="inverse")

        # Jauge visuelle
        st.progress(min(int(proba*100), 100))

        # --- ALERTE FAIRNESS (Nouveau !) ---
        if input_data['home_ownership'] == 'RENT' and decision == "REFUSÉ":
            st.warning(" **Alerte Équité :** Ce client est locataire. Le modèle a un taux d'erreur 15% plus élevé sur ce groupe. Vérification humaine recommandée.")

        # --- SIMULATION FINANCIÈRE ---
        st.subheader("Impact Financier")
        if decision == "ACCORDÉ":
            profit = input_data['loan_amnt'] * 0.10 # 10% interet
            st.write(f" Gain estimé : **+ {profit:,.0f} $**")
        else:
            perte_evitee = input_data['loan_amnt']
            st.write(f" Perte potentielle évitée : **{perte_evitee:,.0f} $**")

    # 3. Affichage Droite (Explication SHAP)
    with col_right:
        st.subheader("Pourquoi cette décision ?")
        with st.spinner("Calcul des facteurs d'influence..."):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_client)

            # Création du graphique
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(shap.Explanation(values=shap_values[0],
                                                  base_values=explainer.expected_value,
                                                  data=X_client.iloc[0],
                                                  feature_names=features),
                                 max_display=12, show=False)
            st.pyplot(fig)

            st.info("ℹ️ **Lecture :** Les barres ROUGES augmentent le risque (poussent vers le refus). Les barres BLEUES baissent le risque (aident le client).")

else:
    st.info(" Saisissez les informations du client dans le menu de gauche et cliquez sur CALCULER.")