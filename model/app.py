import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- CONFIGuration ---
st.set_page_config(page_title="AgriPredict", layout="wide")

# --- STYLE CLEAN & MINIMALISTE ---
st.markdown("""
    <style>
    /* Global */
    .main { background-color: #ffffff; color: #1e1e1e; }
    h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 700; color: #1b3635; }
    
    /* Boutons */
    .stButton>button {
        border-radius: 4px;
        background-color: #1b3635;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        transition: 0.3s;
    }
    .stButton>button:hover { background-color: #2d5a58; border: none; }
    
    /* Cartes de prédiction */
    .result-box {
        padding: 30px;
        background-color: #f0f4f4;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #d1dada;
    }
    .unit-text { font-size: 0.9rem; color: #666; }
    </style>
    """, unsafe_allow_html=True)

# --- CHARGEMENT ---
@st.cache_resource
def load_assets():
    model = joblib.load('model.pkl')
    df = pd.read_csv('../data/yield_df.csv')
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
    return model, df

try:
    pipeline, df_full = load_assets()
except:
    st.error("Erreur : Assurez-vous que 'model.pkl' et le dataset sont présents.")
    st.stop()

# --- NAVIGATION ---
st.sidebar.title("AgriPredict")
page = st.sidebar.radio("Navigation", ["Simulateur de Rendement", "Exploration & Tests Aléatoires"])

# --- PAGE 1 : SIMULATEUR ---
if page == "Simulateur de Rendement":
    st.title("Simulateur de Rendement Agricole")
    st.write("Entrez les paramètres environnementaux pour obtenir une estimation précise.")
    
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Paramètres d'entrée")
        area = st.selectbox("Zone géographique", sorted(df_full['Area'].unique()))
        item = st.selectbox("Culture", sorted(df_full['Item'].unique()))
        
        # Année > 1900
        year = st.number_input("Année", min_value=1901, value=2026, step=1)
        
        # Saisie clavier + curseur possible
        rain = st.number_input("Précipitations (mm/an)", value=1100.0)
        pesticides = st.number_input("Pesticides (tonnes)", value=500.0)
        temp = st.number_input("Température moyenne (°C)", value=20.0)

    with col2:
        st.subheader("Résultat de l'analyse")
        st.write("---")
        if st.button("Lancer la prédiction"):
            input_df = pd.DataFrame({
                'Area': [area], 'Item': [item], 'Year': [year],
                'average_rain_fall_mm_per_year': [rain],
                'pesticides_tonnes': [pesticides], 'avg_temp': [temp]
            })
            
            pred = pipeline.predict(input_df)[0]
            
            st.markdown(f"""
                <div class="result-box">
                    <p style="margin-bottom:0;">RENDEMENT ESTIMÉ</p>
                    <h1 style="color: #1b3635; margin: 0;">{pred:,.2f}</h1>
                    <p class="unit-text">hg/ha (Hectogrammes par Hectare)</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Comparaison rapide
            avg_yield = df_full[df_full['Item'] == item]['hg/ha_yield'].mean()
            st.info(f"Moyenne historique pour {item} : {avg_yield:,.2f} hg/ha")

# --- PAGE 2 : EXPLORATION & TESTS ---
else:
    st.title("Exploration des Données")
    
    st.subheader("Dataset Complet")
    st.dataframe(df_full, use_container_width=True, height=300)
    
    st.write("---")
    st.subheader("Tests Aléatoires")
    st.write("Générez des échantillons au hasard pour tester la précision du modèle.")

    # Utilisation du state pour garder les lignes au rafraîchissement
    if 'random_sample' not in st.session_state:
        st.session_state.random_sample = df_full.sample(5)

    if st.button("Générer 5 nouvelles lignes"):
        st.session_state.random_sample = df_full.sample(5)

    sample = st.session_state.random_sample
    st.table(sample)

    st.write("### Tester une ligne de l'échantillon")
    row_index = st.selectbox("Choisir la ligne à tester (index réel)", sample.index)
    
    if st.button("Prédire cette ligne"):
        selected_row = sample.loc[[row_index]]
        actual_yield = selected_row['hg/ha_yield'].values[0]
        
        # On retire la cible pour la prédiction
        X_test = selected_row.drop('hg/ha_yield', axis=1)
        prediction = pipeline.predict(X_test)[0]
        
        c1, c2 = st.columns(2)
        c1.metric("Valeur Réelle", f"{actual_yield:,.0f} hg/ha")
        c2.metric("Prédiction Modèle", f"{prediction:,.0f} hg/ha", 
                  delta=f"{((prediction-actual_yield)/actual_yield)*100:.2f}% d'écart")

# --- FOOTER ---
st.markdown("<br><br>", unsafe_allow_html=True)
st.caption("AgriPredict Framework | Développé par Meflah Rachel | 2026")