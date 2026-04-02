##fine tuning de hiperparámetros: C = 80 ; epsilon = 7 ; gamma = 0.12
#paper de kermani: C=100, epsilon=5, gamma=0.1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

import os

# --- CONFIGURACIÓN ---
# !!! AJUSTA TU RUTA AQUÍ !!!
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2' 
NOMBRE_ARCHIVO = 'Dataset_Final_Filtrado.csv'
FULL_PATH = os.path.join(RUTA_DATASET, NOMBRE_ARCHIVO)

# --- FUNCIÓN CLARKE ERROR GRID (COMPLETA) ---
def clarke_error_grid_analysis(ref_values, pred_values):
    ref_values = np.array(ref_values)
    pred_values = np.array(pred_values)
    
    # --- 1. CLASIFICACIÓN LÓGICA POR ZONAS ---
    zones = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'E': 0}
    for ref, pred in zip(ref_values, pred_values):
        abs_diff = abs(ref - pred)
        
        # Zona A: Error <= 20% o <= 15mg/dl si ref < 70
        if (ref <= 70 and abs_diff <= 15) or (ref > 70 and abs_diff <= 0.2 * ref):
            zones['A'] += 1
            
        # Zona E: Confusión Hipo/Hiper (Errores peligrosos inversos)
        elif (ref <= 70 and pred >= 180) or (ref >= 180 and pred <= 70):
            zones['E'] += 1
            
        # Zona D: Fallo en detectar (Hipo/Hiper no detectada o inducida)
        elif (ref >= 240 and 70 <= pred <= 180) or (ref <= 70 and 70 <= pred <= 180):
            zones['D'] += 1
            
        # Zona C: Sobre-corrección (Errores que llevarían a tratamiento innecesario)
        # Definición geométrica aproximada basada en las pendientes del paper original
        elif (pred > ref + 110) or (pred < 0.78 * ref - 50): 
            zones['C'] += 1
            
        # Zona B: Error benigno (Resto de casos)
        else:
            zones['B'] += 1

    total = len(ref_values)
    
    # --- 2. VISUALIZACIÓN GEOMÉTRICA COMPLETA ---
    plt.figure(figsize=(9, 9))
    plt.axis([0, 400, 0, 400])
    plt.xlabel('Referencia (mg/dL)', fontsize=12)
    plt.ylabel('Predicción (mg/dL)', fontsize=12)
    plt.title('Clarke Error Grid Analysis (Completo)', fontsize=16)
    
    # Dibujar líneas de las Zonas (Definiciones de Clarke 1987)
    
    # Línea ideal
    plt.plot([0, 400], [0, 400], 'k:', label='Ideal') 
    
    # Límites Zona A (±20%)
    plt.plot([0, 400], [0, 480], 'k-', lw=0.5) # +20%
    plt.plot([0, 400], [0, 320], 'k-', lw=0.5) # -20%
    
    # Líneas específicas de zonas bajas (<70 mg/dl) para Zona A
    # (Ya cubiertas visualmente por el cono, pero reforzamos límites horizontales)
    
    # LÍNEAS ZONA D (Detección fallida)
    plt.plot([70, 70], [84, 400], 'k-', lw=0.5)  # Vertical en 70 (Ref)
    plt.plot([0, 70], [180, 180], 'k-', lw=0.5)  # Horizontal en 180 (Pred)
    plt.plot([70, 400], [180, 180], 'k-', lw=0.5)# Horizontal en 180 (Pred) extendida
    
    # LÍNEAS ZONA C (Sobrecorrección)
    # Superior: pred = ref + 110 (aprox)
    plt.plot([0, 290], [110, 400], 'k-', lw=0.5) 
    # Inferior: pred = (7/9)*ref - (algo), simplificado visualmente para conectar B/C
    plt.plot([130, 400], [0, 230], 'k-', lw=0.5) # Línea aprox C inferior
    
    # LÍNEAS ZONA E (Confusión Inversa)
    # Rectángulos extremos
    # E Superior Izq (Ref < 70, Pred > 180) -> Ya delimitado por líneas D
    # E Inferior Der (Ref > 180, Pred < 70) -> Ya delimitado
    plt.plot([180, 180], [0, 70], 'k-', lw=0.5) # Límite vertical E derecha
    plt.plot([180, 400], [70, 70], 'k-', lw=0.5) # Límite horizontal E derecha

    # --- ETIQUETAS DE ZONAS ---
    # Colocamos las letras en posiciones estratégicas
    plt.text(30, 15, 'A', fontsize=14, fontweight='bold', color='green')
    plt.text(370, 260, 'B', fontsize=14, fontweight='bold', color='blue')
    plt.text(240, 370, 'B', fontsize=14, fontweight='bold', color='blue')
    
    plt.text(120, 350, 'C', fontsize=14, fontweight='bold', color='orange') # C Superior
    plt.text(350, 100, 'C', fontsize=14, fontweight='bold', color='orange') # C Inferior
    
    plt.text(20, 140, 'D', fontsize=14, fontweight='bold', color='red')     # D Izquierda
    plt.text(370, 140, 'D', fontsize=14, fontweight='bold', color='red')    # D Derecha
    
    plt.text(20, 370, 'E', fontsize=14, fontweight='bold', color='purple')  # E Superior
    plt.text(370, 20, 'E', fontsize=14, fontweight='bold', color='purple')  # E Inferior

    # Graficar Puntos
    plt.scatter(ref_values, pred_values, c='blue', s=25, alpha=0.6, edgecolors='k')
    
    # Texto Estadístico Detallado
    stats = "CONTEO FINAL:\n" + "-"*15 + "\n"
    stats += f"Zona A: {zones['A']} ({zones['A']/total*100:.1f}%)\n"
    stats += f"Zona B: {zones['B']} ({zones['B']/total*100:.1f}%)\n"
    stats += f"Zona C: {zones['C']} ({zones['C']/total*100:.1f}%)\n"
    stats += f"Zona D: {zones['D']} ({zones['D']/total*100:.1f}%)\n"
    stats += f"Zona E: {zones['E']} ({zones['E']/total*100:.1f}%)\n"
    stats += "-"*15 + "\n"
    stats += f"Aceptable (A+B): {(zones['A']+zones['B'])/total*100:.1f}%"
    
    plt.text(10, 260, stats, fontsize=9, bbox=dict(facecolor='white', alpha=0.95, edgecolor='black'))
    
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.show()

def main():
    if not os.path.exists(FULL_PATH): print(f"Error: No se encuentra {FULL_PATH}"); return

    print("Cargando datos...")
    df = pd.read_csv(FULL_PATH)
    
    cols_drop = [c for c in ['ID', 'measurement_num', 'Glucose'] if c in df.columns]
    y = df['Glucose'].values
    X_df = df.drop(columns=cols_drop)
    #female=0 porque va primero en el abecedario, male=1
    if 'Gender' in X_df.columns and X_df['Gender'].dtype == 'object':
        X_df['Gender'] = X_df['Gender'].astype('category').cat.codes
    X = X_df.values

    # MODELO
    ##fine tuning de hiperparámetros: C = 80 ; epsilon = 7 ; gamma = 0.12
    #paper de kermani: C=100, epsilon=5, gamma=0.1
    best_svr = SVR(kernel='rbf', C=80, epsilon=7, gamma=0.12)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    fold_data = [] 
    all_y_true, all_y_pred = [], []
    rmse_scores, mae_scores, mard_scores, pearson_scores = [], [], [], []
    r2_scores = []

    print("\n" + "="*75)
    #print(f"{fold_idx + 1:<6} | {rmse:<10.2f} | {mae:<10.2f} | {mard:<9.2f}% | {r_val:<10.4f} | {r2:<10.4f}")
    print(f"{'Fold':<6} | {'RMSE':<10} | {'MAE':<10} | {'MARD':<10} | {'Pearson (r)':<10} ")
    print("-" * 75)

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        best_svr.fit(X_train_scaled, y_train)
        preds = best_svr.predict(X_test_scaled)
        
        # Métricas
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        mard = np.mean(np.abs((y_test - preds) / y_test)) * 100
        r_val = pearsonr(y_test, preds)[0] if len(preds) > 1 else 0
        r2 = r2_score(y_test, preds)  
        r2_scores.append(r2)          

        
        print(f"{fold_idx + 1:<6} | {rmse:<10.2f} | {mae:<10.2f} | {mard:<9.2f}% | {r_val:<10.4f} ")
        
        # Guardar
        rmse_scores.append(rmse)
        mae_scores.append(mae)
        mard_scores.append(mard)
        pearson_scores.append(r_val)
        all_y_true.extend(y_test)
        all_y_pred.extend(preds)
        
        fold_data.append({
            'fold': fold_idx + 1, 'y_test': y_test, 'y_pred': preds, 'r': r_val, 'rmse': rmse
        })

    print("-" * 75)
    print(f"{'MEDIA':<6} | {np.mean(rmse_scores):<10.2f} | {np.mean(mae_scores):<10.2f} | {np.mean(mard_scores):<9.2f}% | {np.mean(pearson_scores):<10.4f} ")
    print("="*75)
    
    # --- GRÁFICA 1: GLOBAL ---
    plt.figure(figsize=(8, 6))
    plt.scatter(all_y_true, all_y_pred, alpha=0.7, color='navy', edgecolors='white', s=60)
    min_v, max_v = min(all_y_true), max(all_y_true)
    plt.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Ideal')
    plt.title(f"1. Predicción Global (5-Fold)\nr promedio={np.mean(pearson_scores):.3f} | RMSE={np.mean(rmse_scores):.2f}")
    plt.xlabel("Real (mg/dL)")
    plt.ylabel("Predicho (mg/dL)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    # --- GRÁFICA 2: SUBPLOTS POR FOLD ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    fig.suptitle('2. Rendimiento Detallado por Pliegue (Fold)', fontsize=16)
    
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, data in enumerate(fold_data):
        ax = axes[i]
        ax.scatter(data['y_test'], data['y_pred'], color=colors[i], alpha=0.7, edgecolors='k')
        
        vmin = min(min(data['y_test']), min(data['y_pred'])) - 5
        vmax = max(max(data['y_test']), max(data['y_pred'])) + 5
        ax.plot([vmin, vmax], [vmin, vmax], 'k--', lw=1)
        
        ax.set_title(f"FOLD {data['fold']}", fontsize=12, fontweight='bold', color=colors[i])
        ax.text(0.05, 0.85, f"r={data['r']:.2f}\nRMSE={data['rmse']:.1f}", 
                transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8), fontsize=9)
        ax.set_xlabel('Real')
        ax.set_ylabel('Predicho')
        ax.grid(True, alpha=0.3)

    axes[5].axis('off')
    plt.show()

    # --- GRÁFICA 3: CLARKE ERROR GRID (COMPLETO) ---
    clarke_error_grid_analysis(all_y_true, all_y_pred)

if __name__ == "__main__":
    main()

'''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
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

    print("Cargando datos y preparando gráficas...")
    df = pd.read_csv(FULL_PATH)
    
    # Preprocesamiento
    cols_drop = [c for c in ['ID', 'measurement_num'] if c in df.columns]
    df = df.drop(columns=cols_drop)
    
    y = df['Glucose'].values
    X = df.drop(columns=['Glucose'])
    if 'Gender' in X.columns and X['Gender'].dtype == 'object':
        X['Gender'] = X['Gender'].astype('category').cat.codes
    X = X.values

    # --- MODELO ---
    # fine tuning de hiperparámetros: C = 80 ; epsilon = 7 ; gamma = 0.12
    best_svr = SVR(kernel='rbf', C=80, epsilon=7, gamma=0.12)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Listas para almacenar resultados por fold
    fold_data = [] 
    all_y_true = []
    all_y_pred = []
    
    # Listas para promedios finales
    rmse_scores, mae_scores, mard_scores, pearson_scores = [], [], [], []

    print("\n" + "="*65)
    print(f"{'Fold':<6} | {'RMSE':<10} | {'MAE':<10} | {'MARD':<10} | {'Pearson (r)':<10}")
    print("-" * 65)
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Estandarizar
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Entrenar y Predecir
        best_svr.fit(X_train_scaled, y_train)
        preds = best_svr.predict(X_test_scaled)
        
        # Calcular métricas del fold
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        mard = np.mean(np.abs((y_test - preds) / y_test)) * 100
        
        if len(preds) > 1:
            r_val, _ = pearsonr(y_test, preds)
        else:
            r_val = 0
        
        # IMPRIMIR EN CONSOLA LA FILA ACTUAL
        print(f"{fold_idx + 1:<6} | {rmse:<10.2f} | {mae:<10.2f} | {mard:<9.2f}% | {r_val:<10.4f}")

        # Guardar para promedios y gráficas
        rmse_scores.append(rmse)
        mae_scores.append(mae)
        mard_scores.append(mard)
        pearson_scores.append(r_val)

        fold_data.append({
            'fold': fold_idx + 1,
            'y_true': y_test,
            'y_pred': preds,
            'rmse': rmse,
            'r': r_val
        })
        all_y_true.extend(y_test)
        all_y_pred.extend(preds)

    print("-" * 65)
    print(f"{'MEDIA':<6} | {np.mean(rmse_scores):<10.2f} | {np.mean(mae_scores):<10.2f} | {np.mean(mard_scores):<9.2f}% | {np.mean(pearson_scores):<10.4f}")
    print("="*65)

    # --- GRÁFICA 1: GLOBAL (TODOS LOS PUNTOS) ---
    plt.figure(figsize=(10, 8))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, data in enumerate(fold_data):
        plt.scatter(data['y_true'], data['y_pred'], color=colors[i], alpha=0.6, 
                    label=f"Fold {data['fold']} (r={data['r']:.2f})", s=50, edgecolors='w')

    min_val = min(min(all_y_true), min(all_y_pred)) - 5
    max_val = max(max(all_y_true), max(all_y_pred)) + 5
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ideal')
    
    r_global = pearsonr(all_y_true, all_y_pred)[0]
    rmse_global = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
    
    plt.title(f'Resultado GLOBAL: Predicción vs Real\n(Pearson r={r_global:.3f} | RMSE={rmse_global:.2f})', fontsize=16)
    plt.xlabel('Glucosa Real (mg/dL)', fontsize=12)
    plt.ylabel('Glucosa Predicha (mg/dL)', fontsize=12)
    plt.legend(title="Desglose por Fold")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

    # --- GRÁFICA 2: SUBPLOTS POR FOLD ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    fig.suptitle('Desglose de Rendimiento por Pliegue (Fold)', fontsize=20)
    
    axes = axes.flatten()
    
    for i, data in enumerate(fold_data):
        ax = axes[i]
        y_t = data['y_true']
        y_p = data['y_pred']
        
        ax.scatter(y_t, y_p, color=colors[i], s=60, alpha=0.7, edgecolors='k')
        
        vmin = min(min(y_t), min(y_p)) - 5
        vmax = max(max(y_t), max(y_p)) + 5
        ax.plot([vmin, vmax], [vmin, vmax], 'k--', lw=1.5)
        
        ax.set_title(f"FOLD {data['fold']}", fontsize=14, fontweight='bold', color=colors[i])
        ax.text(0.05, 0.9, f"r = {data['r']:.3f}\nRMSE = {data['rmse']:.1f}", 
                transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8), fontsize=11)
        ax.set_xlabel('Real')
        ax.set_ylabel('Predicho')
        ax.grid(True, alpha=0.3)

    axes[5].axis('off')
    plt.show()

if __name__ == "__main__":
    main()
'''
'''
#este script grafica ya todos los datos de validación e imprime las metricas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import os

# --- CONFIGURACIÓN ---
# !!! AJUSTA TU RUTA !!!
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2'
NOMBRE_ARCHIVO = 'Dataset_Final_Filtrado.csv'

FULL_PATH = os.path.join(RUTA_DATASET, NOMBRE_ARCHIVO)

# --- FUNCIÓN CLARKE ERROR GRID ---
def clarke_error_grid(ref_values, pred_values, title="Clarke Error Grid"):
    ref_values = np.array(ref_values)
    pred_values = np.array(pred_values)
    
    plt.figure(figsize=(10, 10))
    
    # Límites
    max_val = max(np.max(ref_values), np.max(pred_values)) + 20
    plt.plot([0, max_val], [0, max_val], 'k--', label='Ideal')
    
    # Zonas (Simplificadas para visualización rápida)
    # Zona A: Error < 20%
    # Línea superior: y = x + 0.2x = 1.2x
    plt.plot([0, max_val], [0, max_val * 1.2], 'g-', alpha=0.5, lw=1.5, label='Límite Zona A (+20%)')
    # Línea inferior: y = x - 0.2x = 0.8x
    plt.plot([0, max_val], [0, max_val * 0.8], 'g-', alpha=0.5, lw=1.5, label='Límite Zona A (-20%)')
    
    # Puntos
    plt.scatter(ref_values, pred_values, c='blue', s=40, alpha=0.6, edgecolors='k', label='Predicciones')
    
    plt.title(title, fontsize=16)
    plt.xlabel('Referencia (mg/dL)', fontsize=12)
    plt.ylabel('Estimado (mg/dL)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # Calcular porcentaje en Zona A
    diff = np.abs(ref_values - pred_values)
    zone_a_mask = (diff <= 0.2 * ref_values)
    zone_a_pct = np.mean(zone_a_mask) * 100
    
    plt.text(max_val*0.05, max_val*0.9, f"Zona A: {zone_a_pct:.2f}%", 
             fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
    
    return plt

def main():
    if not os.path.exists(FULL_PATH):
        print(f"Error: No se encuentra {FULL_PATH}")
        return

    print(f"Cargando {NOMBRE_ARCHIVO}...")
    df = pd.read_csv(FULL_PATH)
    
    # Preprocesamiento
    cols_drop = [c for c in ['ID', 'measurement_num'] if c in df.columns]
    df = df.drop(columns=cols_drop)
    
    y = df['Glucose'].values
    X = df.drop(columns=['Glucose'])
    
    if 'Gender' in X.columns and X['Gender'].dtype == 'object':
        X['Gender'] = X['Gender'].astype('category').cat.codes
    
    X = X.values

    # --- CONFIGURACIÓN DEL MODELO ---
    # Hiperparámetros ganadores
    best_C = 100
    best_eps = 5
    best_gamma = 0.1
    
    print(f"\nEvaluando Modelo Final (C={best_C}, eps={best_eps}, gamma={best_gamma})")
    
    # --- 5-FOLD CROSS VALIDATION ---
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    fold = 1
    rmse_scores, mae_scores, mard_scores, pearson_scores = [], [], [], []
    all_y_test, all_y_pred = [], [] # Acumuladores para graficar todo al final
    
    print("\n" + "="*70)
    print(f"{'Fold':<6} | {'RMSE':<10} | {'MAE':<10} | {'MARD':<10} | {'Pearson (r)':<10}")
    print("-" * 70)
    
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Estandarización
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Modelo
        model = SVR(kernel='rbf', C=best_C, epsilon=best_eps, gamma=best_gamma)
        model.fit(X_train_scaled, y_train)
        
        # Predicción
        y_pred = model.predict(X_test_scaled)
        
        # Métricas
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        mard = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        if len(y_test) > 1:
            r_val, _ = pearsonr(y_test, y_pred)
        else:
            r_val = 0
            
        print(f"{fold:<6} | {rmse:<10.2f} | {mae:<10.2f} | {mard:<9.2f}% | {r_val:<10.4f}")
        
        # Guardar métricas y datos
        rmse_scores.append(rmse)
        mae_scores.append(mae)
        mard_scores.append(mard)
        pearson_scores.append(r_val)
        
        all_y_test.extend(y_test)
        all_y_pred.extend(y_pred)
        
        fold += 1

    print("-" * 70)
    print(f"{'MEDIA':<6} | {np.mean(rmse_scores):<10.2f} | {np.mean(mae_scores):<10.2f} | {np.mean(mard_scores):<9.2f}% | {np.mean(pearson_scores):<10.4f}")
    print("="*70)

    # --- GRAFICACIÓN ---
    
    # 1. Scatter Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(all_y_test, all_y_pred, alpha=0.7, color='navy', edgecolors='white', s=60)
    
    # Línea ideal
    min_v = min(min(all_y_test), min(all_y_pred)) - 5
    max_v = max(max(all_y_test), max(all_y_pred)) + 5
    plt.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Referencia Ideal')
    
    plt.title(f'Predicción Final (Datos Filtrados 0.5-8Hz)\nPearson r={np.mean(pearson_scores):.3f}', fontsize=14)
    plt.xlabel('Glucosa Real (mg/dL)')
    plt.ylabel('Glucosa Predicha (mg/dL)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # 2. Clarke Error Grid
    clarke_fig = clarke_error_grid(all_y_test, all_y_pred)
    clarke_fig.show()

if __name__ == "__main__":
    main()
'''
'''import pandas as pd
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
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2' 
NOMBRE_ARCHIVO = 'Dataset_Final_Filtrado.csv' # Usamos el nuevo dataset limpio

FULL_PATH = os.path.join(RUTA_DATASET, NOMBRE_ARCHIVO)

def main():
    if not os.path.exists(FULL_PATH):
        print(f"Falta el archivo: {FULL_PATH}")
        return

    print("Cargando dataset filtrado...")
    df = pd.read_csv(FULL_PATH)
    
    # Preprocesamiento
    cols_drop = [c for c in ['ID', 'measurement_num'] if c in df.columns]
    df = df.drop(columns=cols_drop)
    
    y = df['Glucose'].values
    X = df.drop(columns=['Glucose'])
    if 'Gender' in X.columns and X['Gender'].dtype == 'object':
        X['Gender'] = X['Gender'].astype('category').cat.codes
    X = X.values

    # --- GRID SEARCH ---
    print("\nBuscando mejores hiperparámetros para datos filtrados...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf'))
    ])

    param_grid = {
        'svr__C': [1, 10, 100, 500, 1000],
        'svr__epsilon': [0.01, 0.1, 1, 5],
        'svr__gamma': ['scale', 0.1, 0.01]
    }

    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_root_mean_squared_error', verbose=1)
    grid.fit(X, y)
    
    best_model = grid.best_estimator_
    print(f"\nMejor configuración: {grid.best_params_}")

    # --- EVALUACIÓN FINAL ---
    print("\nEvaluando con 5-Fold CV...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    rmse_list, mard_list, pearson_list = [], [], []
    y_real_all, y_pred_all = [], []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Entrenar modelo optimizado en este fold
        best_model.fit(X_train, y_train) # El pipeline ya incluye el scaler
        preds = best_model.predict(X_test)
        
        # Métricas
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mard = np.mean(np.abs((y_test - preds) / y_test)) * 100
        r_val = pearsonr(y_test, preds)[0] if len(preds) > 1 else 0
        
        rmse_list.append(rmse)
        mard_list.append(mard)
        pearson_list.append(r_val)
        y_real_all.extend(y_test)
        y_pred_all.extend(preds)

    print("\n--- RESULTADOS FINALES (DATOS FILTRADOS) ---")
    print(f"RMSE Promedio: {np.mean(rmse_list):.2f}")
    print(f"MARD Promedio: {np.mean(mard_list):.2f}%")
    print(f"Pearson (r):   {np.mean(pearson_list):.4f}")

    # Scatter Plot
    plt.figure(figsize=(8,6))
    plt.scatter(y_real_all, y_pred_all, alpha=0.6, color='darkgreen')
    plt.plot([min(y_real_all), max(y_real_all)], [min(y_real_all), max(y_real_all)], 'r--')
    plt.xlabel('Real')
    plt.ylabel('Predicho')
    plt.title(f'Predicción con Señales Filtradas (r={np.mean(pearson_list):.2f})')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()'''