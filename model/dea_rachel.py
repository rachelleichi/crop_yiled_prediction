import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from sklearn.preprocessing import LabelEncoder
import warnings

# Configuration globale pour ignorer les alertes de dépréciation et définir le style visuel
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")

# --- 1. INSPECTION ET STATISTIQUES ---

def inspect_data(df):
    """
    Réalise un diagnostic technique du DataFrame : 
    dimensions, types de données et détection des valeurs manquantes.
    """
    print("--- Inspection Initiale ---")
    print(f"Structure : {df.shape}")
    print("\nTypes :\n", df.dtypes)
    print("\nValeurs manquantes :\n", df.isnull().sum())
    print("-" * 30)

def generate_stats_tables(df):
    """
    Génère des statistiques descriptives (moyenne, écart-type, quartiles) 
    pour les colonnes numériques et compte les modalités des variables textuelles.
    """
    print("--- Synthèse Statistique ---")
    print(df.describe().T)
    cat_stats = pd.DataFrame({
        'Variable': ['Area', 'Item'],
        'Nombre d\'unités uniques': [df['Area'].nunique(), df['Item'].nunique()]
    })
    print("\nVariables catégorielles :\n", cat_stats) 
    print("-" * 30)

# --- 2. DISTRIBUTIONS ET CORRÉLATIONS ---

def plot_distribution_histograms(df):
    """
    Affiche la distribution de chaque variable numérique sous forme d'histogramme 
    avec une courbe de densité (KDE) pour identifier les asymétries ou les valeurs aberrantes.
    """
    cols = ['avg_temp', 'Year', 'hg/ha_yield', 'average_rain_fall_mm_per_year', 'pesticides_tonnes']
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(15, 12))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color='teal')
        axes[i].set_title(f"Distribution : {col}")
    if len(axes) > len(cols): fig.delaxes(axes[-1]) # Supprime le dernier graphique vide
    plt.tight_layout()
    plt.show()



def plot_correlation_heatmap(df):
    """
    Calcule et affiche la matrice de corrélation de Pearson.
    Les variables textuelles sont encodées numériquement pour être incluses dans le calcul.
    Une valeur proche de 1 indique une forte corrélation positive.
    """
    df_encoded = df.copy()
    le = LabelEncoder()
    df_encoded['Area'] = le.fit_transform(df_encoded['Area'])
    df_encoded['Item'] = le.fit_transform(df_encoded['Item'])
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Matrice de Corrélation (Heatmap)") 
    plt.show()



# --- 3. ANALYSES ENVIRONNEMENTALES (PAR CULTURE) ---

def plot_environmental_analysis(df):
    """
    Analyse l'impact de la température sur le rendement pour chaque type de culture.
    Utilise des nuages de points (Scatter plots) pour visualiser les tendances thermiques.
    """
    items = df['Item'].unique()
    ncols = 2
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 20))
    axes = axes.flatten()
    
    print("Génération des analyses thermiques...")
    for i, item in enumerate(items):
        item_data = df[df['Item'] == item]
        sns.scatterplot(data=item_data, x='avg_temp', y='hg/ha_yield', ax=axes[i], color='coral', alpha=0.5)
        axes[i].set_xlabel(f"Température (°C) - {item}", fontsize=10)
        axes[i].set_ylabel("hg/ha", fontsize=9)
    
    for j in range(i + 1, len(axes)): fig.delaxes(axes[j])
    plt.subplots_adjust(hspace=0.4, wspace=0.3)
    plt.suptitle("Impact de la Température par Culture", fontsize=16, y=0.92)
    plt.show()

def plot_yield_per_item_boxplot(df):
    """
    Compare la dispersion et les médianes de rendement entre les différentes cultures.
    Permet d'identifier rapidement les cultures les plus productives et les valeurs extrêmes.
    """
    plt.figure(figsize=(14, 7))
    sns.boxplot(x='Item', y='hg/ha_yield', data=df, palette='Set2')
    plt.xticks(rotation=45, ha='right')
    plt.title("Rendement par Culture (hg/ha)") 
    plt.tight_layout()
    plt.show()



# --- 4. ANALYSE PAR GROUPES DE PAYS (SEGMENTATION) ---

def segment_and_plot_countries(df, n_chunks=7):
    """
    Découpe la liste des pays en 7 groupes pour faciliter la lecture des graphiques.
    Affiche le rendement moyen par pays et par culture pour chaque groupe.
    """
    unique_areas = sorted(df['Area'].unique())
    area_chunks = np.array_split(unique_areas, n_chunks)
    
    fig, axes = plt.subplots(n_chunks, 1, figsize=(15, 35))
    for i, chunk in enumerate(area_chunks):
        plot_df = df[df['Area'].isin(chunk)]
        sns.barplot(data=plot_df, x='Area', y='hg/ha_yield', hue='Item', ax=axes[i], ci=None)
        axes[i].set_title(f"Rendement moyen - Groupe {i+1}")
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize='small')
    
    plt.tight_layout(pad=5.0)
    plt.show()

def plot_rain_pesticide_impact(df, n_chunks=7):
    """
    Visualise les apports en pluie et l'utilisation des pesticides par pays.
    Aide à comprendre les facteurs intensifs de production par zone géographique.
    """
    unique_areas = sorted(df['Area'].unique())
    area_chunks = np.array_split(unique_areas, n_chunks)
    
    for i, chunk in enumerate(area_chunks):
        chunk_df = df[df['Area'].isin(chunk)].groupby('Area').mean(numeric_only=True).reset_index()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
        
        sns.barplot(data=chunk_df, x='Area', y='average_rain_fall_mm_per_year', ax=ax1, palette="Blues_d")
        ax1.set_title(f"Groupe {i+1} : Pluie Moyenne (mm)")
        ax1.tick_params(axis='x', rotation=45)
        
        sns.barplot(data=chunk_df, x='Area', y='pesticides_tonnes', ax=ax2, palette="Oranges_d")
        ax2.set_title(f"Groupe {i+1} : Pesticides (tonnes)")
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()

def plot_world_map(df):
    """
    Génère une carte choroplèthe mondiale montrant le rendement moyen.
    Utilise Geopandas pour lier les données de rendement aux frontières géographiques.
    """
    world_url = "https://raw.githubusercontent.com/python-visualization/folium/master/examples/data/world-countries.json"
    try:
        world = gpd.read_file(world_url)
        avg_yield = df.groupby('Area')['hg/ha_yield'].mean().reset_index()
        merged = world.merge(avg_yield, left_on='name', right_on='Area', how='left')
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))
        merged.plot(column='hg/ha_yield', ax=ax, cmap='YlGn', legend=True, missing_kwds={'color': 'lightgrey'})
        plt.title("Répartition mondiale des rendements (hg/ha)")
        plt.show()
    except Exception as e: 
        print(f"Erreur lors de la génération de la carte : {e}")

# --- 5. POINT D'ENTRÉE DU SCRIPT ---

def main():
    """
    Orchestre la séquence complète de l'analyse exploratoire.
    """
    try:
        df = pd.read_csv('../data/yield_df.csv')
        if 'Unnamed: 0' in df.columns: df.drop('Unnamed: 0', axis=1, inplace=True)
    except FileNotFoundError:
        print("Erreur : Le fichier de données est introuvable.")
        return

    # Exécution méthodique de l'EDA
    inspect_data(df)
    generate_stats_tables(df)
    plot_distribution_histograms(df)
    plot_correlation_heatmap(df)
    plot_world_map(df)
    plot_yield_per_item_boxplot(df)
    
    # Analyses segmentées par groupes de pays
    segment_and_plot_countries(df)
    plot_rain_pesticide_impact(df)
    
    # Impact climatique
    plot_environmental_analysis(df)
    
    print("\nAnalyse EDA complète terminée avec succès.")

if __name__ == "__main__":
    main()