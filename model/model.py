import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

# =================================================================
# PARTIE 4 : MODÉLISATION (PRÉPARATION, ENTRAÎNEMENT, VALIDATION)
# =================================================================

def get_preprocessor():
    """
    Configure le moteur de transformation des données.
    Utilise OneHotEncoding pour convertir les variables textuelles en vecteurs numériques
    exploitables par les algorithmes de calcul.
    """
    categorical_features = ['Area', 'Item']
    return ColumnTransformer(
        transformers=[
            # drop='first' permet d'éviter la redondance statistique (dummy variable trap)
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ], 
        remainder='passthrough' # Conserve les colonnes numériques sans modification
    )

def prepare_data(df):
    """
    Sépare les variables explicatives (X) de la variable cible (y).
    y correspond au rendement (hg/ha_yield) que le modèle doit prédire.
    """
    X = df.drop(['hg/ha_yield'], axis=1)
    y = df['hg/ha_yield']
    return X, y

def get_model_list():
    """
    Initialise une collection d'algorithmes de régression.
    Inclut des modèles linéaires, basés sur les arbres et du boosting pour comparaison.
    """
    return [
        ('KNN', KNeighborsRegressor()),
        ('Decision Tree', DecisionTreeRegressor(random_state=42)),
        ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
        ('Bagging Regressor', BaggingRegressor(n_estimators=150, random_state=42)),
        ('Gradient Boosting', GradientBoostingRegressor(random_state=42, learning_rate=0.1, max_depth=3)),
        ('XGBoost', XGBRegressor(n_estimators=100, random_state=42))
    ]

def evaluate_multiple_models(X_train_proc, X_test_proc, y_train, y_test):
    """
    Réalise un entraînement rapide et calcule les métriques de performance standards.
    Permet d'identifier la précision (R2) et l'erreur moyenne (MAE/MAPE) sur le jeu de test.
    """
    print("\n--- ÉTAPE 2 : ENTRAÎNEMENT ET COMPARAISON (SPLIT 80/20) ---")
    models = get_model_list()
    results = []
    
    # Formatage de l'en-tête du tableau de bord des scores
    print(f"{'Modèle':<20} | {'R2':<7} | {'MAE':<9} | {'MSE':<11} | {'MAPE':<7} | {'Acc %':<6}")
    print("-" * 85)

    for name, model in models:
        # Entraînement du modèle sur les données transformées
        model.fit(X_train_proc, y_train)
        # Génération des prédictions sur les données jamais vues (test)
        y_pred = model.predict(X_test_proc)
        
        # Calcul des indicateurs de performance
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        
        results.append({'Model': name, 'R2': r2, 'MAE': mae, 'MSE': mse, 'MAPE': mape, 'Accuracy': r2*100})
        print(f"{name:<20} | {r2:<7.3f} | {mae:<9.1f} | {mse:<11.1f} | {mape:<7.3f} | {r2*100:<6.1f}")
        
    return pd.DataFrame(results)

def perform_all_models_cv(X_proc, y, n_folds=5):
    """
    Exécute une validation croisée (K-Fold) pour garantir la robustesse des résultats.
    Le dataset est découpé en N parties pour s'assurer que le modèle généralise bien.
    """
    print(f"\n--- ÉTAPE 3 : VALIDATION CROISÉE (K={n_folds}) ---")
    models = get_model_list()
    # Initialisation de la méthode de découpage (mélange aléatoire activé)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    best_mean_r2 = -np.inf
    best_model_obj = None
    best_model_name = ""

    for name, model in models:
        # Calcul du score moyen sur les différents plis (folds)
        scores = cross_val_score(model, X_proc, y, cv=kf, scoring='r2')
        mean_score = scores.mean()
        print(f"  {name:<20} => R2 Moyen : {mean_score:.4f}")
        
        # Sélection algorithmique du meilleur modèle (Champion)
        if mean_score > best_mean_r2:
            best_mean_r2 = mean_score
            best_model_obj = model
            best_model_name = name

    print(f"\nChampion détecté : {best_model_name} (R2: {best_mean_r2:.4f})")
    return best_model_obj

def main():
    """
    Point d'entrée principal du script.
    Gère l'interface utilisateur en ligne de commande et orchestre le flux de données.
    """
    try:
        # Chargement du dataset nettoyé
        df = pd.read_csv('../data/yield_df.csv')
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)
    except FileNotFoundError:
        print("Erreur : Le fichier de données est introuvable au chemin spécifié.")
        return

    # Préparation des structures de données
    X_full, y_full = prepare_data(df)
    preprocessor = get_preprocessor()
    
    # Variables de stockage pour les étapes suivantes
    X_train_proc, X_test_proc, y_train, y_test = [None]*4
    best_model = None

    while True:
        print("\n" + "="*45)
        print("      INTERFACE DE MODÉLISATION PRÉDICTIVE")
        print("="*45)
        print("1. Préparation et encodage des données")
        print("2. Évaluation comparative (Split 80/20)")
        print("3. Validation Croisée et export du Pipeline")
        print("4. Quitter")
        
        choix = input("\nAction requise : ")

        if choix == '1':
            # Phase de transformation et découpage initial
            X_proc = preprocessor.fit_transform(X_full)
            X_train_proc, X_test_proc, y_train, y_test = train_test_split(
                X_proc, y_full, test_size=0.20, random_state=42
            )
            print("Transformation terminée. Données prêtes pour l'entraînement.")
        
        elif choix == '2':
            if X_train_proc is None:
                print("Erreur : Veuillez exécuter l'étape 1 (Préparation) au préalable.")
            else:
                evaluate_multiple_models(X_train_proc, X_test_proc, y_train, y_test)
        
        elif choix == '3':
            if X_train_proc is None:
                print("Erreur : Veuillez exécuter l'étape 1 (Préparation) au préalable.")
            else:
                # Application de la validation croisée sur l'ensemble des données
                X_p = preprocessor.transform(X_full)
                best_model = perform_all_models_cv(X_p, y_full)
                
                # Création d'un Pipeline complet intégrant le traitement ET le modèle
                # C'est cet objet qui sera utilisé par l'application web/Streamlit
                final_pipeline = Pipeline([
                    ('preprocessor', preprocessor),
                    ('regressor', best_model)
                ])
                
                print("\nEntraînement final du Pipeline sur le dataset complet...")
                final_pipeline.fit(X_full, y_full)
                
                # Sauvegarde sur disque pour utilisation ultérieure
                joblib.dump(final_pipeline, 'model.pkl')
                print("Succès : 'model.pkl' généré et prêt pour le déploiement.")
        
        elif choix == '4':
            print("Fermeture du programme.")
            break

if __name__ == "__main__":
    main()