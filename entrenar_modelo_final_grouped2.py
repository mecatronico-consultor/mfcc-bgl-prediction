import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import os

# --- CONFIGURACIÓN ---
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2' 
NOMBRE_ARCHIVO = 'Dataset_Final_Filtrado.csv'
FULL_PATH = os.path.join(RUTA_DATASET, NOMBRE_ARCHIVO)

# --- FUNCIÓN AUXILIAR: DETERMINAR ZONA ---
def get_clarke_zone(ref, pred):
    """
    Retorna la letra de la zona (A, B, C, D, E) para un par (ref, pred).
    Basado en las definiciones geométricas estándar de Clarke.
    """
    abs_diff = abs(ref - pred)
    
    # ZONA A: Dentro del 20% o < 70mg/dl con error absoluto < 15
    if (ref <= 70 and abs_diff <= 15) or (ref > 70 and abs_diff <= 0.2 * ref):
        return 'A'
    
    # ZONA E: Errores peligrosos (confusión hipo/hiper inversa)
    if (ref <= 70 and pred >= 180) or (ref >= 180 and pred <= 70):
        return 'E'
    
    # ZONA D: Fallo en detectar (ref en rangos extremos, pred en rango normal 70-180)
    if (ref >= 240 and 70 <= pred <= 180) or (ref <= 70 and 70 <= pred <= 180):
        return 'D'
    
    # ZONA C: Sobrecorrección
    if (70 <= ref <= 290 and pred >= ref + 110) or (130 <= ref <= 180 and pred <= (7/8)*ref - 50):
        return 'C'
    
    # ZONA B: Todo lo que no es A, pero no es crítico (C, D, E)
    return 'B'

# --- FUNCIÓN CLARKE ERROR GRID ---
def clarke_error_grid(ref_values, pred_values, patient_ids, title="Clarke Error Grid (Global)"):
    
    ref_values = np.array(ref_values)
    pred_values = np.array(pred_values)
    patient_ids = np.array(patient_ids)
    
    # 1. CALCULAR ZONAS Y PACIENTES
    zones = []
    zone_indices = {'A': [], 'B': [], 'C': [], 'D': [], 'E': []}
    
    for i, (r, p) in enumerate(zip(ref_values, pred_values)):
        z = get_clarke_zone(r, p)
        zones.append(z)
        zone_indices[z].append(i)
        
    total = len(zones)
    # Evitar división por cero si total es 0
    pcts = {z: (len(zone_indices[z])/total)*100 if total > 0 else 0 for z in zone_indices}

    # 2. IMPRIMIR REPORTE DE PACIENTES EN CONSOLA
    print("\n" + "="*80)
    print("ANÁLISIS DE PACIENTES POR ZONAS DE CLARKE")
    print("="*80)
    for z in ['A', 'B', 'C', 'D', 'E']:
        count = len(zone_indices[z])
        print(f"ZONA {z}: {pcts[z]:6.2f}% ({count} mediciones)")
        
        # Si no es zona A y hay pacientes, imprimimos quiénes son
        if z != 'A' and count > 0:
            idxs = zone_indices[z]
            unique_patients = np.unique(patient_ids[idxs])
            print(f"  -> Pacientes en Zona {z}: {list(unique_patients)}")
            
    print("="*80 + "\n")

    # 3. GRAFICAR (Ajustado a 400x400)
    plt.figure(figsize=(10, 10))
    
    # --- AJUSTE DE EJES ---
    plt.xlim(0, 400)
    plt.ylim(0, 400)
    plt.gca().set_aspect('equal', adjustable='box') # Hace que el cuadrado sea perfecto
    
    plt.xlabel('Glucosa Referencia (mg/dL)', fontsize=12)
    plt.ylabel('Glucosa Estimada (mg/dL)', fontsize=12)
    plt.title(title, fontsize=16)

    # --- DIBUJAR LÍNEAS DE LAS ZONAS ---
    # Línea Ideal (45 grados)
    plt.plot([0, 400], [0, 400], 'k:', label='Ideal')
    
    # Límites Zona A (Verde)
    # Superior: y = 1.2x. Llega a y=400 cuando x=333.33
    plt.plot([0, 400], [0, 480], 'g-', lw=1.5, label='Límite Zona A') 
    # Inferior: y = 0.8x. Llega a y=320 cuando x=400
    plt.plot([0, 400], [0, 320], 'g-', lw=1.5)
    
    # Líneas Zona D (Rojo/Negro)
    plt.plot([0, 70], [180, 180], 'k-', lw=1)
    plt.plot([70, 70], [0, 180], 'k-', lw=1)
    plt.plot([240, 240], [70, 180], 'k-', lw=1)
    plt.plot([240, 400], [70, 70], 'k-', lw=1)
    plt.plot([240, 400], [180, 180], 'k-', lw=1)
    
    # Líneas Zona E (Morado/Negro)
    plt.plot([70, 70], [180, 400], 'k-', lw=1) 
    plt.plot([180, 180], [0, 70], 'k-', lw=1)
    plt.plot([0, 70], [180, 180], 'k-', lw=1) # Repite visualmente
    
    # Líneas Zona C (Naranja/Negro)
    # Diagonal Superior
    plt.plot([0, 400], [110, 510], 'k-', lw=0.5) 
    # Diagonal Inferior
    plt.plot([0, 400], [-50, 300], 'k-', lw=0.5)

    # --- GRAFICAR PUNTOS ---
    plt.scatter(ref_values, pred_values, c='blue', s=20, alpha=0.5, edgecolors='k', linewidth=0.5, label='Predicciones')

    # --- TEXTO DE PORCENTAJES EN LA GRÁFICA ---
    plt.text(30, 10, f"A: {pcts['A']:.1f}%", fontsize=11, fontweight='bold', color='green')
    plt.text(350, 20, f"B: {pcts['B']:.1f}%", fontsize=10)
    plt.text(140, 360, f"C: {pcts['C']:.1f}%", fontsize=10)
    plt.text(260, 120, f"D: {pcts['D']:.1f}%", fontsize=10)
    plt.text(20, 380, f"E: {pcts['E']:.1f}%", fontsize=10)
    
    # Cuadro resumen
    text_res = "\n".join([f"Zona {z}: {pcts[z]:.2f}%" for z in ['A', 'B', 'C', 'D', 'E']])
    plt.text(280, 280, text_res, 
             fontsize=10, bbox=dict(facecolor='white', edgecolor='black', alpha=0.9))

    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6)
    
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

    y = df['Glucose'].values
    cols_drop = [c for c in ['ID', 'measurement_num', 'Glucose'] if c in df.columns]
    X_df = df.drop(columns=cols_drop)
    
    if 'Gender' in X_df.columns and X_df['Gender'].dtype == 'object':
        X_df['Gender'] = X_df['Gender'].astype('category').cat.codes
    
    X = X_df.values

    # --- MODELO ---
    best_svr = SVR(kernel='rbf', C=80, epsilon=7, gamma=0.12)
    gkf = GroupKFold(n_splits=5)

    # Acumuladores globales
    all_y_true = []
    all_y_pred = []
    all_ids_test = [] 

    rmse_list, mard_list, r_list = [], [], []

    print("\n" + "="*80)
    print("RESULTADOS POR PLIEGUE (PACIENTES DESCONOCIDOS)")
    print("="*80)
    print(f"{'Fold':<6} | {'Pacientes Test':<20} | {'RMSE':<10} | {'MARD':<10} | {'Pearson (r)':<10}")
    print("-" * 80)

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Guardar IDs de este fold
        ids_current_fold = groups[test_idx]

        test_pacs = np.unique(ids_current_fold)
        pacs_str = str(test_pacs[:3]) + "..." if len(test_pacs) > 3 else str(test_pacs)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        best_svr.fit(X_train_scaled, y_train)
        preds = best_svr.predict(X_test_scaled)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mard = np.mean(np.abs((y_test - preds) / y_test)) * 100
        r_val = pearsonr(y_test, preds)[0] if len(preds) > 1 else 0
        
        print(f"{fold_idx + 1:<6} | {str(len(test_pacs)) + ' pacs ' + pacs_str:<20} | {rmse:<10.2f} | {mard:<9.2f}% | {r_val:<10.4f}")
        
        rmse_list.append(rmse)
        mard_list.append(mard)
        r_list.append(r_val)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(preds)
        all_ids_test.extend(ids_current_fold)

    print("-" * 80)
    print(f"{'MEDIA':<29} | {np.mean(rmse_list):<10.2f} | {np.mean(mard_list):<9.2f}% | {np.mean(r_list):<10.4f}")
    print("="*80)

    # --- GRÁFICAS FINALES ---
    print("\nGenerando Clarke Error Grid con análisis de pacientes...")
    
    #  - Etiqueta contextual, aunque aquí generamos la imagen con código
    clarke_fig = clarke_error_grid(all_y_true, all_y_pred, all_ids_test)
    clarke_fig.show()

if __name__ == "__main__":
    main()