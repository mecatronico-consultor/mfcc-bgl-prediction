import pandas as pd
import numpy as np
import os
import warnings
from scipy.signal import savgol_filter, find_peaks, butter, sosfiltfilt
import librosa

# --- CONFIGURACIÓN ---
# !!! AJUSTA TU RUTA AQUÍ !!!
RUTA_DATASET = r'C:/Users/ian_4/Desktop/iabc/DIA/CUARTO SEMESTRE/analisis_2' 

# Parámetros de Señal
FS = 2175 
SKIP_SECONDS = 2        # Ignorar inicio initial two seconds discarded
WINDOW_EXT_MS = 20      # Framing + - 20 ms frame centered peak

# Parámetros MFCC
MFCC_COEFFS = 12    
N_MELS = 20         
FREQ_MIN = 1     #frequency for mel filter   
FREQ_MAX = 4.5      #frequency for mel filter based on Heart rate variability excluding non cardiac components

# --- 1. FILTRO ROBUSTO (SOS) ---
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """
    Filtro Pasa-Banda estable (SOS) para eliminar deriva y ruido HF.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    sos = butter(order, [low, high], btype='band', output='sos')
    y = sosfiltfilt(sos, data)
    return y

# --- 2. EXTRACCIÓN DE CARACTERÍSTICAS ---
def extract_sdfmfcc_final(signal_values, fs):
    
    # A. PRE-PROCESAMIENTO ROBUSTO
    # 1. Filtro Butterworth (Limpieza profunda)
    try:
        clean_signal = butter_bandpass_filter(signal_values, 0.5, 8.0, fs, order=4) #bandpass filter 0.5 hz to 8 hz
    except:
        return np.zeros(MFCC_COEFFS)
    
    # 2. Suavizado Savgol (Pulido de picos)
    window_length = 15 #window lenght 15 ms
    if window_length % 2 == 0: window_length += 1
    try:
        smooth_signal = savgol_filter(clean_signal, window_length=window_length, polyorder=3) #window lenght 15 ms
    except:
        smooth_signal = clean_signal

    # B. DETECCIÓN DE PICOS
    signal_range = np.max(smooth_signal) - np.min(smooth_signal)
    if signal_range < 1e-6: return np.zeros(MFCC_COEFFS)
        
    prominence_val = signal_range * 0.10 #prominence maximum criteria
    distance_samples = int(fs / 2.5)    #minimum inter-peak distance constraint
    
    systolic_peaks, _ = find_peaks(smooth_signal, distance=distance_samples, prominence=prominence_val)
    diastolic_peaks, _ = find_peaks(-smooth_signal, distance=distance_samples, prominence=prominence_val)

    # C. FRAMING & MFCC
    ext_samples = int((WINDOW_EXT_MS / 1000) * fs)
    mfcc_list = []

    all_points = []
    for p in systolic_peaks: all_points.append((p, 'S'))
    for p in diastolic_peaks: all_points.append((p, 'D'))
    all_points.sort(key=lambda x: x[0])

    for i in range(len(all_points) - 1):
        idx_curr, _ = all_points[i]
        idx_next, _ = all_points[i+1]

        # Usamos la señal LIMPIA para extraer MFCC (mejor SNR)
        start = max(0, idx_curr - ext_samples) #-20ms frame peak
        end = min(len(smooth_signal), idx_next + ext_samples)  #+20ms frame peak
        
        segment = smooth_signal[start:end] # <-- Importante: Extraer de la señal filtrada

        if len(segment) < 10: continue

        # MFCC
        segment = segment.astype(float)
        n_fft_res = 16384 #FFT window size to ensure spectral resolution because of low frequency nature of PPG signal

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mfccs = librosa.feature.mfcc(y=segment, sr=fs,
                                             n_mfcc=MFCC_COEFFS,
                                             n_mels=N_MELS,
                                             fmin=FREQ_MIN, fmax=FREQ_MAX,
                                             n_fft=n_fft_res,
                                             hop_length=len(segment)+1, 
                                             center=True)
            
            mfcc_mean = np.mean(mfccs, axis=1)
            if not np.all(mfcc_mean == 0) and not np.isnan(mfcc_mean).any():
                mfcc_list.append(mfcc_mean)

        except Exception:
            continue

    if not mfcc_list: return np.zeros(MFCC_COEFFS)
    return np.mean(mfcc_list, axis=0)

# --- 3. EJECUCIÓN ---
def main():
    path_total = os.path.join(RUTA_DATASET, 'Total.csv')
    if not os.path.exists(path_total):
        print("Error: No se encuentra Total.csv")
        return

    print("Generando dataset filtrado (Butterworth 0.5-8Hz)...")
    df_total = pd.read_csv(path_total)
    df_total['measurement_num'] = df_total.groupby('ID').cumcount() + 1
    
    extracted_features = []
    valid_indices = [] 

    total_files = len(df_total)
    
    for index, row in df_total.iterrows():
        p_id = row['ID']
        m_num = row['measurement_num']
        filename = f"signal_{p_id:02d}_{m_num:04d}.csv"
        filepath = os.path.join(RUTA_DATASET, filename)
        
        if os.path.exists(filepath):
            try:
                df_signal = pd.read_csv(filepath, header=None)
                raw_vals = pd.to_numeric(df_signal.iloc[:, 0], errors='coerce').dropna().values
                
                # Recorte inicial
                start_idx = int(SKIP_SECONDS * FS)
                if len(raw_vals) > start_idx:
                    vals_cut = raw_vals[start_idx:]
                    
                    # Extracción
                    feats = extract_sdfmfcc_final(vals_cut, FS)
                    
                    if not np.all(feats == 0):
                        extracted_features.append(feats)
                        valid_indices.append(index)
            except:
                pass
        
        if (index + 1) % 10 == 0: print(f"Procesando {index + 1}/{total_files}...")

    # Guardar
    if len(extracted_features) > 0:
        cols_mfcc = [f'MFCC_{i+1}' for i in range(MFCC_COEFFS)]
        df_feats = pd.DataFrame(extracted_features, columns=cols_mfcc)
        df_demo = df_total.loc[valid_indices].reset_index(drop=True)
        
        df_final = pd.concat([df_demo, df_feats], axis=1)
        
        cols = [c for c in df_final.columns if c != 'measurement_num']
        if 'Glucose' in cols:
            cols.remove('Glucose')
            cols.append('Glucose')
        df_final = df_final[cols]
        
        out_path = os.path.join(RUTA_DATASET, 'Dataset_Final_Filtrado.csv')
        df_final.to_csv(out_path, index=False)
        print(f"\n¡LISTO! Dataset guardado en: {out_path}")
        print(f"Muestras válidas: {len(df_final)}")
    else:
        print("No se generaron datos válidos.")

if __name__ == "__main__":
    main()