import wfdb
import numpy as np
import pandas as pd
import neurokit2 as nk

def load_data(record_path, sampfrom=0, sampto=None):
    print(f"Loading record: {record_path} from {sampfrom} to {sampto}")
    try:
        record = wfdb.rdrecord(record_path, sampfrom=sampfrom, sampto=sampto)
        try:
            annotation = wfdb.rdann(record_path, 'st', sampfrom=sampfrom, sampto=sampto) # 'st' for sleep stages in slpdb
        except:
            annotation = None
            print("No annotation found or failed to load.")

        
        print(f"Signal shape: {record.p_signal.shape}")
        print(f"Sampling frequency: {record.fs}")
        if annotation:
            print(f"Annotation symbols: {set(annotation.symbol)}")
            print(f"Annotation aux_note: {set(annotation.aux_note)}")
        
        return record, annotation
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

def calculate_hrv_metrics(rpeaks, fs):
    # Calculate RR intervals in milliseconds
    rr_intervals = np.diff(rpeaks) / fs * 1000
    
    if len(rr_intervals) < 2:
        return {'MeanRR': np.nan, 'SDNN': np.nan, 'RMSSD': np.nan, 'LF_HF': np.nan}
        
    mean_rr = np.mean(rr_intervals)
    sdnn = np.std(rr_intervals, ddof=1) # Sample standard deviation
    diff_rr = np.diff(rr_intervals)
    rmssd = np.sqrt(np.mean(diff_rr**2))
    
    # Simple LF/HF approximation (very rough without spectral analysis)
    # Using SDNN/RMSSD as a proxy for Sympathovagal balance 
    # (SDNN reflects total variability, RMSSD reflects parasympathetic)
    # High Ratio -> Sympathetic dominance?
    # Actually, let's keep it simple or use neurokit2.hrv_frequency if needed
    # For now, just a placeholder or derived metric
    if rmssd > 0:
        lf_hf_proxy = sdnn / rmssd
    else:
        lf_hf_proxy = 1.0
        
    return {
        'MeanRR': mean_rr,
        'SDNN': sdnn,
        'RMSSD': rmssd,
        'LF_HF': lf_hf_proxy 
    }

def process_ecg(record):
    fs = record.fs
    ecg_signal = record.p_signal[:, 0] # Assuming channel 0 is ECG
    
    # Normalize signal if needed or neurokit handles it
    # neurokit2 usually expects clean signal, but has cleaning functions
    print("Cleaning ECG signal...")
    ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=fs, method="neurokit")
    
    print("Detecting R-peaks...")
    _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
    rpeaks = info['ECG_R_Peaks']
    print(f"Detected {len(rpeaks)} R-peaks")
    
    
    # Calculate global HRV for the whole record (rough mood indicator)
    hrv = calculate_hrv_metrics(rpeaks, fs)
    print(f"Global HRV: {hrv}")
    
    return rpeaks, hrv

def extract_features_from_record(record, annotation=None):
    fs = record.fs
    ecg_signal = record.p_signal[:, 0]
    
    print("Cleaning and detecting heartbeats for feature extraction...")
    ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
    rpeaks = info['ECG_R_Peaks']
    
    epoch_len = 30 # seconds
    epoch_samples = int(epoch_len * fs)
    num_epochs = len(ecg_signal) // epoch_samples
    
    features_list = []
    
    print(f"Extracting features from {num_epochs} epochs...")
    labels = []
    
    # Check if annotation is provided
    annotation_samples = None
    annotation_notes = None
    
    if annotation:
        annotation_samples = annotation.sample
        annotation_notes = annotation.aux_note
    
    data = []

    for i in range(num_epochs):
        start_sample = i * epoch_samples
        end_sample = (i + 1) * epoch_samples
        
        # Filter rpeaks in this range
        epoch_rpeaks = rpeaks[(rpeaks >= start_sample) & (rpeaks < end_sample)]
        
        # Calculate HRV
        hrv = calculate_hrv_metrics(epoch_rpeaks, fs)
        
        # Find label for this epoch
        label = 'Unknown'
        if annotation:
            # Find annotation that starts closest to or before start_sample
            # For simplicity, assume annotations are every 30s directly
            # Or find the annotation index where sample <= start_sample
            idx = np.searchsorted(annotation_samples, start_sample, side='right') - 1
            if idx >= 0:
                label = annotation_notes[idx]
                # Clean label (slpdb uses 'W', '1', '2', '3', '4', 'R', 'M')
                # Map '4' to '3' (N3) often combined
                label = label.replace('\x00', '').strip() # Remove potential null bytes
        
        row = hrv.copy()
        row['label'] = label
        row['epoch_idx'] = i
        data.append(row)
        
    return pd.DataFrame(data)




if __name__ == "__main__":
    record_path = "data/slp01a"
    record, annotation = load_data(record_path, sampto=30000)
    if record:
        df = extract_features_from_record(record, annotation)
        print(df.head())
