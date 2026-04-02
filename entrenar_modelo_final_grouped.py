import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import os

# --- CONFIGURACIÓN ---
# !!! AJUSTA TU RUTA AQUÍ !!!
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2' 
NOMBRE_ARCHIVO = 'Dataset_Final_Filtrado.csv'

FULL_PATH = os.path.join(RUTA_DATASET, NOMBRE_ARCHIVO)

# --- FUNCIÓN CLARKE ERROR GRID ---
def clarke_error_grid(ref_values, pred_values, title="Clarke Error Grid (Group Validation)"):
    """
    Grafica el análisis clínico de Clarke.
    Zona A: Clínicamente exacto (Error < 20%)
    Zona B: Error > 20% pero sin riesgo clínico grave
    """
    ref_values = np.array(ref_values)
    pred_values = np.array(pred_values)
    
    plt.figure(figsize=(10, 10))
    
    # Límites máximos para la gráfica
    max_val = max(np.max(ref_values), np.max(pred_values)) + 50
    
    # --- ZONAS ---
    # Línea Ideal (x=y)
    plt.plot([0, max_val], [0, max_val], 'k--', label='Ideal')
    
    # Zona A: Error dentro del +/- 20%
    # y = x + 20% -> y = 1.2x
    # y = x - 20% -> y = 0.8x
    plt.plot([0, max_val], [0, max_val * 1.2], 'g-', lw=1)
    plt.plot([0, max_val], [0, max_val * 0.8], 'g-', lw=1)
    
    # Zona B: Fuera del 20% pero benigno
    # Definición simplificada para visualización rápida:
    # Todo lo que no es A, pero está "cerca".
    # (El Clarke completo tiene definiciones geométricas complejas para C, D, E,
    #  aquí graficamos las líneas principales de A para referencia visual).

    # Puntos de dispersión
    plt.scatter(ref_values, pred_values, c='blue', s=40, alpha=0.6, edgecolors='k', label='Pacientes Nuevos')
    
    # Calcular porcentaje en Zona A
    diff_abs = np.abs(ref_values - pred_values)
    # Zona A se define estricta como error <= 20% del valor de referencia o <= 70mg/dl si la referencia es baja
    # Usaremos la definición porcentual estándar para este rango:
    zone_a_mask = (diff_abs <= 0.20 * ref_values)
    zone_a_pct = np.mean(zone_a_mask) * 100
    
    # Texto informativo
    plt.text(max_val*0.05, max_val*0.95, f"ZONA A (Verde): {zone_a_pct:.2f}%", 
             fontsize=12, bbox=dict(facecolor='white', edgecolor='green', alpha=0.9))
    
    plt.title(title, fontsize=16)
    plt.xlabel('Glucosa Referencia (mg/dL)', fontsize=12)
    plt.ylabel('Glucosa Estimada (mg/dL)', fontsize=12)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    
    return plt

def main():
    if not os.path.exists(FULL_PATH):
        print(f"Error: No se encuentra {FULL_PATH}")
        return

    print("Cargando datos para Validación por Grupos...")
    df = pd.read_csv(FULL_PATH)
    
    # --- PREPARACIÓN ---
    if 'ID' in df.columns:
        groups = df['ID'].values
    else:
        print("Error: Se requiere columna ID para GroupKFold.")
        return

    # Separar Target y Features
    y = df['Glucose'].values
    cols_drop = [c for c in ['ID', 'measurement_num', 'Glucose'] if c in df.columns]
    X_df = df.drop(columns=cols_drop)
    
    if 'Gender' in X_df.columns and X_df['Gender'].dtype == 'object':
        X_df['Gender'] = X_df['Gender'].astype('category').cat.codes
    
    X = X_df.values

    # --- MODELO ---
    # Hiperparámetros refinados
    best_svr = SVR(kernel='rbf', C=80, epsilon=7, gamma=0.12)
    gkf = GroupKFold(n_splits=5)

    # Acumuladores globales
    all_y_true = []
    all_y_pred = []
    
    # Listas de métricas por fold
    rmse_list, mard_list, r_list = [], [], []

    print("\n" + "="*80)
    print("RESULTADOS POR PLIEGUE (PACIENTES DESCONOCIDOS)")
    print("="*80)
    print(f"{'Fold':<6} | {'Pacientes Test':<20} | {'RMSE':<10} | {'MARD':<10} | {'Pearson (r)':<10}")
    print("-" * 80)

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Info de pacientes en test
        test_pacs = np.unique(groups[test_idx])
        pacs_str = str(test_pacs[:3]) + "..." if len(test_pacs) > 3 else str(test_pacs)
        
        # Estandarización
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Entrenar y Predecir
        best_svr.fit(X_train_scaled, y_train)
        preds = best_svr.predict(X_test_scaled)
        
        # Calcular Métricas
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mard = np.mean(np.abs((y_test - preds) / y_test)) * 100
        r_val = pearsonr(y_test, preds)[0] if len(preds) > 1 else 0
        
        # Imprimir
        print(f"{fold_idx + 1:<6} | {str(len(test_pacs)) + ' pacs ' + pacs_str:<20} | {rmse:<10.2f} | {mard:<9.2f}% | {r_val:<10.4f}")
        
        # Guardar
        rmse_list.append(rmse)
        mard_list.append(mard)
        r_list.append(r_val)
        all_y_true.extend(y_test)
        all_y_pred.extend(preds)

    print("-" * 80)
    print(f"{'MEDIA':<29} | {np.mean(rmse_list):<10.2f} | {np.mean(mard_list):<9.2f}% | {np.mean(r_list):<10.4f}")
    print("="*80)

    # --- GRÁFICAS FINALES ---
    
    # 1. Clarke Error Grid
    print("\nGenerando Clarke Error Grid...")
    clarke_fig = clarke_error_grid(all_y_true, all_y_pred)
    
    clarke_fig.show()
    
    # 2. Scatter Plot Global (Opcional, pero útil para ver la tendencia lineal simple)
    plt.figure(figsize=(8, 6))
    plt.scatter(all_y_true, all_y_pred, alpha=0.6, color='navy')
    min_v, max_v = min(all_y_true), max(all_y_true)
    plt.plot([min_v, max_v], [min_v, max_v], 'r--', label='Ideal')
    plt.title(f"Correlación Global (r={np.mean(r_list):.3f})")
    plt.xlabel("Real")
    plt.ylabel("Predicho")
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()