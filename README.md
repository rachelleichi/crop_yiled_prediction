# AgriPredict : Système de Prédiction du Rendement Agricole

Ce projet utilise le Machine Learning pour estimer le rendement des cultures (en hg/ha) en fonction de variables environnementales et climatiques. Il comprend une phase d'analyse exploratoire, un script d'entraînement automatisé et une interface web interactive.

## Structure du Projet

```text
crop_yield_prediction/
├── data/
│   └── yield_df.csv          # Jeu de données source (FAO / World Bank)
└── model/
    ├── app.py                # Application Web Streamlit
    ├── dea_rachel.py         # Analyse Exploratoire des Données (EDA)
    ├── model.py              # Script d'entraînement et sélection du champion
    ├── model.pkl             # Pipeline final (Preprocessing + Modèle)
    └── requirements.txt      # Dépendances du projet

```

## Fonctionnalités Principales

### 1. Analyse Exploratoire (dea_rachel.py)

Ce script permet de comprendre les données avant la modélisation :

* Statistiques descriptives et détection des valeurs manquantes.
* Visualisation des distributions et des corrélations (heatmap).
* Analyse de l'impact de la température sur le rendement par type de culture.
* Cartographie mondiale de la productivité agricole.

### 2. Entraînement et Automatisation (model.py)

Le script de modélisation gère le cycle de vie complet de l'IA :

* **Prétraitement** : Encodage des variables catégorielles (Area, Item) via OneHotEncoder.
* **Comparaison de Modèles** : Évaluation de KNN, Decision Tree, Random Forest, Bagging, Gradient Boosting et XGBoost.
* **Validation Croisée** : Utilisation de K-Fold pour garantir la stabilité des résultats.

### 3. Interface Utilisateur (app.py)

Une application web développée avec Streamlit permettant :

* **Simulateur de rendement** : Saisie manuelle des paramètres pour obtenir une prédiction immédiate.
* **Mode Exploration** : Visualisation du dataset et tests de performance sur des échantillons aléatoires.

## Performances du Modèle

Le système évalue les modèles selon plusieurs métriques de régression pour garantir la fiabilité des prédictions :

* **R² (Coefficient de détermination)** : Mesure la capacité du modèle à expliquer la variance des données. Les modèles sélectionnés (XGBoost/Random Forest) atteignent généralement un score de **0.987**.
* **MAE (Mean Absolute Error)** : Indique l'erreur moyenne en valeur absolue.
* **MAPE (Mean Absolute Percentage Error)** : Représente l'erreur relative en pourcentage, cruciale pour comprendre l'imprécision par rapport au volume de rendement.
* **Validation Croisée (CV)** : Le score R² moyen est calculé sur 5 plis (folds) pour s'assurer que le modèle est robuste et ne fait pas de surapprentissage (overfitting).

## Installation et Utilisation

### Installation

1. Accédez au répertoire du modèle :
```bash
cd crop_yield_prediction/model

```


2. Installez les bibliothèques nécessaires :
```bash
pip install -r requirements.txt

```



### Lancement

* Pour lancer l'analyse exploratoire : `python dea_rachel.py`
* Pour entraîner le modèle : `python model.py`
* Pour démarrer l'interface web : `streamlit run app.py`

---

Développé par Meflah Rachel | 2026
