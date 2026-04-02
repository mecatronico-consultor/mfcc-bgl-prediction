import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import os

# --- CONFIGURACIÓN ---
# !!! AJUSTA TU RUTA !!!
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2'
NOMBRE_ARCHIVO = 'Dataset_Final_Filtrado.csv'

FULL_PATH = os.path.join(RUTA_DATASET, NOMBRE_ARCHIVO)

def main():
    if not os.path.exists(FULL_PATH):
        print(f"Error: No se encuentra {FULL_PATH}")
        return

    print(f"Cargando {NOMBRE_ARCHIVO} para Fine-Tuning...")
    df = pd.read_csv(FULL_PATH)
    
    # Limpieza básica
    cols_drop = [c for c in ['ID', 'measurement_num'] if c in df.columns]
    df = df.drop(columns=cols_drop)
    
    y = df['Glucose'].values
    X = df.drop(columns=['Glucose'])
    if 'Gender' in X.columns and X['Gender'].dtype == 'object':
        X['Gender'] = X['Gender'].astype('category').cat.codes
    X = X.values

    # --- DEFINIR PIPELINE ---
    # Es crucial usar Pipeline para que el escalado se haga DENTRO de la validación
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf'))
    ])

    # --- REJILLA DE FINE-TUNING (ALTA PRECISIÓN) ---
    # Centrada en tus resultados previos: C=100, eps=5, gamma=0.1
    print("\nIniciando búsqueda granular (esto tomará un momento)...")
    
    param_grid = {
        'svr__C': [80, 90, 100, 110, 120, 150],       # Alrededor de 100
        'svr__epsilon': [3, 4, 4.5, 5, 5.5, 6, 7],    # Alrededor de 5
        'svr__gamma': [0.05, 0.08, 0.1, 0.12, 0.15]   # Alrededor de 0.1
    }

    # GridSearch con validación cruzada interna de 5 pliegues
    grid = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=5, 
        scoring='neg_root_mean_squared_error',
        verbose=1,
        n_jobs=-1 # Usa todos los núcleos del procesador
    )
    
    grid.fit(X, y)
    
    print("\n" + "="*50)
    print("RESULTADOS DEL FINE-TUNING")
    print("="*50)
    print(f"Mejor C:       {grid.best_params_['svr__C']}")
    print(f"Mejor Epsilon: {grid.best_params_['svr__epsilon']}")
    print(f"Mejor Gamma:   {grid.best_params_['svr__gamma']}")
    print("-" * 50)
    
    # --- EVALUACIÓN FINAL CON LOS MEJORES PARÁMETROS REFINADOS ---
    print("\nValidando el modelo refinado con 5-Fold CV...")
    
    best_model = grid.best_estimator_ # Ya contiene el modelo con los mejores params
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    rmse_scores, pearson_scores = [], []
    y_real_all, y_pred_all = [], []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # GridSearch ya re-entrenó el best_model con todo X, 
        # pero para ser rigurosos con el CV, debemos ajustar en cada fold.
        # Extraemos los params y creamos una instancia nueva.
        bp = grid.best_params_
        model_fold = SVR(
            kernel='rbf', 
            C=bp['svr__C'], 
            epsilon=bp['svr__epsilon'], 
            gamma=bp['svr__gamma']
        )
        
        # Scaling manual dentro del loop para control total
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        model_fold.fit(X_train_s, y_train)
        preds = model_fold.predict(X_test_s)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        if len(y_test) > 1:
            r_val, _ = pearsonr(y_test, preds)
        else:
            r_val = 0
            
        rmse_scores.append(rmse)
        pearson_scores.append(r_val)
        y_real_all.extend(y_test)
        y_pred_all.extend(preds)

    print(f"RMSE Promedio Refinado: {np.mean(rmse_scores):.4f}")
    print(f"Pearson (r) Refinado:   {np.mean(pearson_scores):.4f}")
    
    # Gráfica Rápida
    plt.figure(figsize=(8,6))
    plt.scatter(y_real_all, y_pred_all, alpha=0.6, c='purple')
    plt.plot([min(y_real_all), max(y_real_all)], [min(y_real_all), max(y_real_all)], 'k--')
    plt.title(f"Resultado Post-Tuning (r={np.mean(pearson_scores):.3f})")
    plt.xlabel("Real")
    plt.ylabel("Predicho")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()