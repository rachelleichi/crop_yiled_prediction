import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- CONFIGURATION DE L'INTERFACE ---
# Définit le titre de l'onglet, l'icône et utilise toute la largeur de l'écran
st.set_page_config(page_title="AgriPredict", page_icon="🌱", layout="wide")

# --- INJECTION DE STYLE CSS PERSONNALISÉ ---
# Permet de modifier l'apparence par défaut de Streamlit pour un rendu minimaliste
st.markdown("""
    <style>
    /* Couleur de fond de l'application */
    .main { background-color: #ffffff; color: #1e1e1e; }
    
    /* Typographie des titres */
    h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 700; color: #1b3635; }
    
    /* Personnalisation des boutons */
    .stButton>button {
        border-radius: 4px;
        background-color: #1b3635;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        transition: 0.3s;
    }
    .stButton>button:hover { background-color: #2d5a58; border: none; }
    
    /* Conteneur pour l'affichage du résultat de prédiction */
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

# --- CHARGEMENT DES RESSOURCES (MODÈLE ET DONNÉES) ---
# @st.cache_resource permet de garder le modèle en mémoire vive
# Cela évite de recharger le fichier .pkl à chaque interaction utilisateur
@st.cache_resource
def load_assets():
    # Chargement du pipeline complet (Preprocess + Modèle)
    model = joblib.load('model.pkl')
    # Chargement du dataset pour alimenter les menus déroulants
    df = pd.read_csv('../data/yield_df.csv')
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
    return model, df

# Gestion d'erreur au cas où les fichiers sources seraient manquants
try:
    pipeline, df_full = load_assets()
except Exception as e:
    st.error("Erreur critique : Fichiers sources introuvables. Veuillez vérifier le chemin du dataset et du modèle.")
    st.stop()

# --- STRUCTURE DE LA BARRE LATÉRALE ---
st.sidebar.title("AgriPredict")
# Menu de navigation entre les deux fonctionnalités principales
page = st.sidebar.radio("Navigation", ["Simulateur de Rendement", "Exploration & Tests Aléatoires"])

# =================================================================
# PAGE 1 : SIMULATEUR DE RENDEMENT
# =================================================================
if page == "Simulateur de Rendement":
    st.title("Simulateur de Rendement Agricole")
    st.write("Interface de saisie des paramètres environnementaux pour l'estimation prédictive.")
    
    # Division de la page en deux colonnes
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Paramètres d'entrée")
        # Récupération dynamique des valeurs uniques pour les menus déroulants
        area = st.selectbox("Zone géographique", sorted(df_full['Area'].unique()))
        item = st.selectbox("Culture", sorted(df_full['Item'].unique()))
        
        # Champs de saisie numérique (autorise la frappe au clavier)
        year = st.number_input("Année", min_value=1901, value=2026, step=1)
        rain = st.number_input("Précipitations (mm/an)", value=1100.0)
        pesticides = st.number_input("Pesticides (tonnes)", value=500.0)
        temp = st.number_input("Température moyenne (°C)", value=20.0)

    with col2:
        st.subheader("Résultat de l'analyse")
        st.write("---")
        
        # Déclenchement de la prédiction au clic
        if st.button("Lancer la prédiction"):
            # Préparation des données saisies dans un format DataFrame identique au training
            input_df = pd.DataFrame({
                'Area': [area], 'Item': [item], 'Year': [year],
                'average_rain_fall_mm_per_year': [rain],
                'pesticides_tonnes': [pesticides], 'avg_temp': [temp]
            })
            
            # Utilisation du pipeline pour la prédiction (inclut l'encodage automatique)
            pred = pipeline.predict(input_df)[0]
            
            # Affichage stylisé du résultat
            st.markdown(f"""
                <div class="result-box">
                    <p style="margin-bottom:0;">RENDEMENT ESTIMÉ</p>
                    <h1 style="color: #1b3635; margin: 0;">{pred:,.2f}</h1>
                    <p class="unit-text">hg/ha (Hectogrammes par Hectare)</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Indicateur contextuel : calcul de la moyenne historique pour comparaison
            avg_yield = df_full[df_full['Item'] == item]['hg/ha_yield'].mean()
            st.info(f"Moyenne historique mondiale pour {item} : {avg_yield:,.2f} hg/ha")

# =================================================================
# PAGE 2 : EXPLORATION DES DONNÉES ET TESTS DE PRÉCISION
# =================================================================
else:
    st.title("Exploration des Données")
    
    # Affichage interactif du dataset complet (tri, recherche activés)
    st.subheader("Dataset de référence")
    st.dataframe(df_full, use_container_width=True, height=300)
    
    st.write("---")
    st.subheader("Tests de validation aléatoires")
    st.write("Vérification de la cohérence du modèle sur des échantillons réels.")

    # Utilisation de st.session_state pour conserver les mêmes données lors des interactions
    if 'random_sample' not in st.session_state:
        st.session_state.random_sample = df_full.sample(5)

    # Bouton pour rafraîchir l'échantillon aléatoire
    if st.button("Générer 5 nouvelles lignes"):
        st.session_state.random_sample = df_full.sample(5)

    sample = st.session_state.random_sample
    st.table(sample) # Affichage sous forme de tableau statique plus lisible

    st.write("### Comparaison Valeur Réelle vs Prédiction")
    # Sélection d'une ligne spécifique du tableau ci-dessus
    row_index = st.selectbox("Choisir l'index de la ligne à tester", sample.index)
    
    if st.button("Comparer avec le modèle"):
        selected_row = sample.loc[[row_index]]
        actual_yield = selected_row['hg/ha_yield'].values[0]
        
        # Extraction des caractéristiques sans la cible (target)
        X_test = selected_row.drop('hg/ha_yield', axis=1)
        # Prédiction sur cette ligne spécifique
        prediction = pipeline.predict(X_test)[0]
        
        # Affichage des métriques comparatives avec delta (écart en %)
        c1, c2 = st.columns(2)
        c1.metric("Valeur Réelle", f"{actual_yield:,.0f} hg/ha")
        c2.metric("Prédiction", f"{prediction:,.0f} hg/ha", 
                  delta=f"{((prediction-actual_yield)/actual_yield)*100:.2f}% d'écart")

# --- PIED DE PAGE ---
st.markdown("<br><br>", unsafe_allow_html=True)
st.caption("Système AgriPredict v1.0 | Développé par Meflah Rachel | 2026")