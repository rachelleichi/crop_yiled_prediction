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
    """Crée le transformateur pour les variables catégorielles."""
    categorical_features = ['Area', 'Item']
    return ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ], remainder='passthrough'
    )

def prepare_data(df):
    """Sépare X et y et initialise le préprocesseur."""
    X = df.drop(['hg/ha_yield'], axis=1)
    y = df['hg/ha_yield']
    return X, y

def get_model_list():
    """Définit la liste des modèles avec tes hyperparamètres optimisés."""
    return [
        ('KNN', KNeighborsRegressor()),
        ('Decision Tree', DecisionTreeRegressor(random_state=42)),
        ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
        ('Bagging Regressor', BaggingRegressor(n_estimators=150, random_state=42)),
        ('Gradient Boosting', GradientBoostingRegressor(random_state=42, learning_rate=0.1, max_depth=3)),
        ('XGBoost', XGBRegressor(n_estimators=100, random_state=42))
    ]

def evaluate_multiple_models(X_train_proc, X_test_proc, y_train, y_test):
    """Évaluation classique sur le split 80/20."""
    print("\n--- ÉTAPE 2 : ENTRAÎNEMENT ET COMPARAISON (SPLIT 80/20) ---")
    models = get_model_list()
    results = []
    
    print(f"{'Modèle':<20} | {'R2':<7} | {'MAE':<9} | {'MSE':<11} | {'MAPE':<7} | {'Acc %':<6}")
    print("-" * 85)

    for name, model in models:
        model.fit(X_train_proc, y_train)
        y_pred = model.predict(X_test_proc)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        
        results.append({'Model': name, 'R2': r2, 'MAE': mae, 'MSE': mse, 'MAPE': mape, 'Accuracy': r2*100})
        print(f"{name:<20} | {r2:<7.3f} | {mae:<9.1f} | {mse:<11.1f} | {mape:<7.3f} | {r2*100:<6.1f}")
        
    return pd.DataFrame(results)

def perform_all_models_cv(X_proc, y, n_folds=5):
    """Validation croisée pour chaque modèle."""
    print(f"\n--- ÉTAPE 3 : VALIDATION CROISÉE (K={n_folds}) ---")
    models = get_model_list()
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    best_mean_r2 = -np.inf
    best_model_obj = None
    best_model_name = ""

    for name, model in models:
        scores = cross_val_score(model, X_proc, y, cv=kf, scoring='r2')
        mean_score = scores.mean()
        print(f"  {name:<20} => R2 Moyen : {mean_score:.4f}")
        
        if mean_score > best_mean_r2:
            best_mean_r2 = mean_score
            best_model_obj = model
            best_model_name = name

    print(f"\n🏆 Champion : {best_model_name} (R2: {best_mean_r2:.4f})")
    return best_model_obj

# --- MENU PRINCIPAL ---

def main():
    try:
        df = pd.read_csv('../data/yield_df.csv')
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)
    except FileNotFoundError:
        print("Fichier introuvable.")
        return

    X_full, y_full = prepare_data(df)
    preprocessor = get_preprocessor()
    
    # Objets pour le stockage
    X_train_proc, X_test_proc, y_train, y_test = [None]*4
    best_model = None

    while True:
        print("\n" + "="*45)
        print("      MENU MODÉLISATION AGRICOLE")
        print("="*45)
        print("1. Préparation des données")
        print("2. Comparaison (Split 80/20)")
        print("3. Validation Croisée & Sauvegarde PIPELINE")
        print("4. Quitter")
        
        choix = input("\nChoix : ")

        if choix == '1':
            X_proc = preprocessor.fit_transform(X_full)
            X_train_proc, X_test_proc, y_train, y_test = train_test_split(
                X_proc, y_full, test_size=0.20, random_state=42
            )
            print("Données prêtes et encodées.")
        
        elif choix == '2':
            if X_train_proc is None:
                print("Lancer l'étape 1 d'abord.")
            else:
                evaluate_multiple_models(X_train_proc, X_test_proc, y_train, y_test)
        
        elif choix == '3':
            if X_train_proc is None:
                print("Lancer l'étape 1 d'abord.")
            else:
                # 1. On trouve le meilleur modèle sur les données déjà transformées
                X_p = preprocessor.transform(X_full)
                best_model = perform_all_models_cv(X_p, y_full)
                
                # 2. On crée le Pipeline pour le déploiement (GUI/Web)
                # Il contient le preprocessor ET le modèle final
                final_pipeline = Pipeline([
                    ('preprocessor', preprocessor),
                    ('regressor', best_model)
                ])
                
                # 3. Entraînement final sur données BRUTES (important pour la GUI)
                print("\nFinalisation du Pipeline complet...")
                final_pipeline.fit(X_full, y_full)
                
                # 4. Exportation
                joblib.dump(final_pipeline, 'model.pkl')
                print("'model.pkl' sauvegardé. Prêt pour l'interface graphique !")
        
        elif choix == '4':
            break

if __name__ == "__main__":
    main()