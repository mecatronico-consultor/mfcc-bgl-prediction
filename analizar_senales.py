import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks, butter, sosfiltfilt

# --- 1. CONFIGURACIÓN ---
# !!! AJUSTA ESTA RUTA !!!
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2' 

FS = 2175
SKIP_SECONDS = 2        
DURATION_VIEW_SEC = 10  
PLOTS_PER_FIGURE = 5    

# --- 2. FILTRO BUTTERWORTH ESTABLE (SOS) ---
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """
    Filtro Pasa-Banda Butterworth robusto usando SOS.
    Rango: 0.5 Hz - 8 Hz
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Usamos 'sos' para evitar errores numéricos con Fs alta
    sos = butter(order, [low, high], btype='band', output='sos')
    y = sosfiltfilt(sos, data)
    return y

# --- 3. LÓGICA DE PROCESAMIENTO ---
def procesar_senal(signal_full, fs):
    # A. Recorte
    start_idx = int(SKIP_SECONDS * fs)
    end_idx = start_idx + int(DURATION_VIEW_SEC * fs)
    
    if start_idx >= len(signal_full): return None
    if end_idx > len(signal_full): end_idx = len(signal_full)
    
    raw_segment = signal_full[start_idx:end_idx]
    
    # B. FILTRADO (Butterworth SOS)
    # Filtramos entre 0.5 Hz y 8.0 Hz
    try:
        filtered_signal = butter_bandpass_filter(raw_segment, 0.5, 8.0, fs, order=4)
    except Exception as e:
        print(f"Error en filtro: {e}")
        return None
    
    # C. Suavizado Savgol (Pulido final)
    window_length = 15
    if window_length % 2 == 0: window_length += 1
    
    try:
        smooth_signal = savgol_filter(filtered_signal, window_length=window_length, polyorder=3)
    except:
        smooth_signal = filtered_signal

    # D. Detección de Picos
    signal_range = np.max(smooth_signal) - np.min(smooth_signal)
    
    # Si la señal sigue plana tras el filtro, retornamos None
    if signal_range < 1e-6: 
        return None
    
    prominence_val = signal_range * 0.10
    distance_samples = int(fs / 2.5) 
    
    systolic_peaks, _ = find_peaks(smooth_signal, distance=distance_samples, prominence=prominence_val)
    diastolic_peaks, _ = find_peaks(-smooth_signal, distance=distance_samples, prominence=prominence_val)
    
    return {
        'time': (np.arange(len(raw_segment)) / fs) + SKIP_SECONDS,
        'raw': raw_segment,
        'clean': smooth_signal,
        'sys': systolic_peaks,
        'dia': diastolic_peaks
    }

# --- 4. EJECUCIÓN ---
def main():
    path_total = os.path.join(RUTA_DATASET, 'Total.csv')
    if not os.path.exists(path_total):
        print("No se encuentra Total.csv")
        return

    df_total = pd.read_csv(path_total)
    df_total['measurement_num'] = df_total.groupby('ID').cumcount() + 1
    
    print(f"Graficando lote por lote...")
    
    for start_i in range(0, len(df_total), PLOTS_PER_FIGURE):
        end_i = min(start_i + PLOTS_PER_FIGURE, len(df_total))
        batch = df_total.iloc[start_i:end_i]
        
        fig, axes = plt.subplots(nrows=len(batch), ncols=1, figsize=(15, 3 * len(batch)), constrained_layout=True)
        if len(batch) == 1: axes = [axes]
        
        fig.suptitle(f'Signals {start_i+1} - {end_i} | Filter 0.5-8Hz', fontsize=16)
        
        for idx, (ax, (_, row)) in enumerate(zip(axes, batch.iterrows())):
            p_id = row['ID']
            m_num = row['measurement_num']
            filename = f"signal_{p_id:02d}_{m_num:04d}"
            path_csv = os.path.join(RUTA_DATASET, filename + ".csv")
            
            if os.path.exists(path_csv):
                try:
                    df_sig = pd.read_csv(path_csv, header=None)
                    vals = pd.to_numeric(df_sig.iloc[:, 0], errors='coerce').dropna().values
                    
                    data = procesar_senal(vals, FS)
                    
                    if data is not None:
                        # 1. Normalización Z-Score para visualización
                        # Esto permite ver ambas señales en la misma escala aunque tengan offsets distintos
                        raw_norm = (data['raw'] - np.mean(data['raw'])) / (np.std(data['raw']) + 1e-9)
                        clean_norm = (data['clean'] - np.mean(data['clean'])) / (np.std(data['clean']) + 1e-9)
                        
                        # Graficar
                        ax.plot(data['time'], raw_norm, color='lightgray', lw=1, label='Raw (Norm)')
                        ax.plot(data['time'], clean_norm, color='black', lw=1.2, label='Filtered (Norm)')
                        
                        # Picos
                        if len(data['sys']) > 0:
                            ax.plot(data['time'][data['sys']], clean_norm[data['sys']], 'ro', ms=5, label='Sistole')
                        if len(data['dia']) > 0:
                            ax.plot(data['time'][data['dia']], clean_norm[data['dia']], 'go', ms=5, label='Diastole')
                        
                        ax.set_title(f"{filename} | Glucose: {row['Glucose']}", fontweight='bold')
                        if idx == 0: ax.legend(loc='upper right')
                    else:
                        ax.text(0.5, 0.5, "Señal plana o inválida tras filtrado", ha='center', color='red')
                except Exception as e:
                     ax.text(0.5, 0.5, f"Error: {e}", ha='center', color='red')
            else:
                ax.text(0.5, 0.5, f"Archivo {filename} no encontrado", ha='center')

        plt.show()

if __name__ == "__main__":
    main()