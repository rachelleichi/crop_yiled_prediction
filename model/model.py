import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
import joblib

# =================================================================
# PARTIE 4 : MODÉLISATION (PRÉPARATION, ENTRAÎNEMENT, VALIDATION)
# =================================================================

def prepare_and_split_data(df):
    """
    Prépare les données : sépare les features de la cible, encode 
    les variables catégorielles et effectue le split 80/20.
    """
    print("\n--- ÉTAPE 1 : PRÉPARATION ET SPLIT ---")
    X = df.drop(['hg/ha_yield'], axis=1)
    y = df['hg/ha_yield']
    
    categorical_features = ['Area', 'Item']
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ], remainder='passthrough'
    )
    
    X_processed = preprocessor.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.20, random_state=42
    )
    
    print(f"Forme après encodage : {X_processed.shape}")
    print(f"Taille : Entraînement = {X_train.shape[0]} | Test = {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, X_processed, y


def get_model_list():
    """Définit et retourne la liste des modèles à tester."""
    return [
        ('KNN', KNeighborsRegressor()),
        ('Decision Tree', DecisionTreeRegressor(random_state=42)),
        ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
        ('Bagging Regressor', BaggingRegressor(n_estimators=100, random_state=42)),
        ('Gradient Boosting', GradientBoostingRegressor(random_state=42)),
        ('XGBoost', XGBRegressor(n_estimators=100, random_state=42))
    ]


def evaluate_multiple_models(X_train, X_test, y_train, y_test):
    """
    Entraîne les modèles sur le split et affiche les métriques (R2, MAE, MSE, MAPE, Acc).
    """
    print("\n--- ÉTAPE 2 : ENTRAÎNEMENT ET COMPARAISON (SPLIT 80/20) ---")
    models = get_model_list()
    results = []
    
    # En-tête du tableau
    print(f"{'Modèle':<20} | {'R2':<7} | {'MAE':<9} | {'MSE':<11} | {'MAPE':<7} | {'Acc %':<6}")
    print("-" * 80)

    for name, model in models:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        accuracy = r2 * 100
        
        results.append({'Model': name, 'R2': r2, 'MAE': mae, 'MSE': mse, 'MAPE': mape, 'Accuracy': accuracy})
        print(f"{name:<20} | {r2:<7.3f} | {mae:<9.1f} | {mse:<11.1f} | {mape:<7.3f} | {accuracy:<6.1f}")
        
    return pd.DataFrame(results)


def perform_all_models_cv(X, y, n_folds=5):
    """
    Exécute la validation croisée (K-Fold) pour CHAQUE modèle et affiche les scores.
    Retourne le meilleur modèle basé sur le score moyen.
    """
    print(f"\n--- ÉTAPE 3 : VALIDATION CROISÉE POUR CHAQUE MODÈLE (K={n_folds}) ---")
    models = get_model_list()
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    best_mean_r2 = -np.inf
    best_model_obj = None
    best_model_name = ""

    for name, model in models:
        print(f"\nÉvaluation de : {name}")
        scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
        
        for i, score in enumerate(scores):
            print(f"  Fold {i+1} : R2 = {score:.4f}")
        
        mean_score = scores.mean()
        print(f"  => Score R2 Moyen : {mean_score:.4f}")
        
        if mean_score > best_mean_r2:
            best_mean_r2 = mean_score
            best_model_obj = model
            best_model_name = name

    print(f"\n🏆 Meilleur modèle après CV : {best_model_name} (R2 Moyen = {best_mean_r2:.4f})")
    return best_model_obj


# --- MENU INTERACTIF ---

def main():
    try:
        df = pd.read_csv('../data/yield_df.csv')
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)
    except FileNotFoundError:
        print("Erreur : Fichier '../data/yield_df.csv' introuvable.")
        return

    # Variables de contrôle
    X_train, X_test, y_train, y_test, X_full, y_full = [None]*6
    best_model_cv = None

    while True:
        print("\n" + "="*45)
        print("      MENU MODÉLISATION AGRICOLE")
        print("="*45)
        print("1. Préparation et Split des données (80/20)")
        print("2. Comparaison simple (R2, MAE, MSE, MAPE)")
        print("3. Validation Croisée (Tous les modèles) & Sauvegarde")
        print("4. Quitter")
        
        choix = input("\nVotre choix (1-4) : ")

        if choix == '1':
            X_train, X_test, y_train, y_test, X_full, y_full = prepare_and_split_data(df)
        
        elif choix == '2':
            if X_train is None:
                print("⚠️ Erreur : Veuillez d'abord exécuter l'étape 1.")
            else:
                evaluate_multiple_models(X_train, X_test, y_train, y_test)
        
        elif choix == '3':
            if X_full is None:
                print("⚠️ Erreur : Veuillez d'abord exécuter l'étape 1.")
            else:
                # CV pour tous les modèles
                best_model_cv = perform_all_models_cv(X_full, y_full)
                
                # Entraînement final du meilleur modèle sur tout le dataset pour la sauvegarde
                print(f"\nFinalisation et sauvegarde du modèle : {best_model_cv.__class__.__name__}...")
                best_model_cv.fit(X_full, y_full)
                joblib.dump(best_model_cv, 'model.pkl')
                print("✅ Modèle 'model.pkl' sauvegardé avec succès.")
        
        elif choix == '4':
            print("Arrêt du programme.")
            break
        else:
            print("Choix invalide.")

if __name__ == "__main__":
    main()