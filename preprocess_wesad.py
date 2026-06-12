import os
import pickle
import numpy as np
import pandas as pd
import neurokit2 as nk

def process_wesad(base_dir="data/WESAD", output_csv="data/wesad_dataset.csv"):
    print(f"Loading WESAD from {base_dir}...")
    records = []
    fs = 700 # WESAD Chest ECG sampling rate
    
    subjects = [d for d in os.listdir(base_dir) if d.startswith('S') and os.path.isdir(os.path.join(base_dir, d))]
    print(f"Found {len(subjects)} subjects: {subjects}")
    
    for subject in subjects:
        pkl_path = os.path.join(base_dir, subject, f"{subject}.pkl")
        if not os.path.exists(pkl_path):
            continue
            
        print(f"Processing {subject}...")
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f, encoding='latin1')
                
            ecg_data = data['signal']['chest']['ECG'].flatten()
            labels = data['label'].flatten() # Label at length of 700Hz signal
            
            # Epochs of 30 seconds
            epoch_len = 30
            epoch_samples = int(epoch_len * fs)
            num_epochs = len(ecg_data) // epoch_samples
            
            print(f"Cleaning {len(ecg_data)} samples into {num_epochs} epochs for {subject}...")
            
            # Clean whole signal first for better peak detection (can be memory intensive, maybe clean per epoch)
            # To save memory, we'll process epoch by epoch
            
            for epoch in range(num_epochs):
                start_idx = epoch * epoch_samples
                end_idx = start_idx + epoch_samples
                
                ecg_epoch = ecg_data[start_idx:end_idx]
                label_epoch = set(labels[start_idx:end_idx])
                
                # Finding the dominant label
                dominant_label = max(label_epoch, key=lambda x: list(labels[start_idx:end_idx]).count(x))
                
                # WESAD Labels:
                # 0 = not defined / transient
                # 1 = baseline
                # 2 = stress
                # 3 = amusement
                # 4 = meditation
                
                if dominant_label == 0:
                    continue # Skip transitional/unlabeled data
                    
                try:
                    ecg_cleaned = nk.ecg_clean(ecg_epoch, sampling_rate=fs, method="neurokit")
                    _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
                    rpeaks = info['ECG_R_Peaks']
                    
                    rr_intervals = np.diff(rpeaks) / fs * 1000
                    if len(rr_intervals) < 2:
                        continue
                        
                    mean_rr = np.mean(rr_intervals)
                    sdnn = np.std(rr_intervals, ddof=1)
                    rmssd = np.sqrt(np.mean(np.diff(rr_intervals)**2))
                    lf_hf_proxy = sdnn / rmssd if rmssd > 0 else 1.0
                    
                    records.append({
                        'subject': subject,
                        'epoch': epoch,
                        'MeanRR': mean_rr,
                        'SDNN': sdnn,
                        'RMSSD': rmssd,
                        'LF_HF': lf_hf_proxy,
                        'Stress_Label': dominant_label
                    })
                except Exception as e:
                    # Some epochs might fail peak detection
                    pass
        except Exception as e:
            print(f"Error on {subject}: {e}")
            
    df = pd.DataFrame(records)
    print(f"Processed {len(df)} WESAD epochs.")
    df.to_csv(output_csv, index=False)
    print(f"Saved to {output_csv}")

if __name__ == "__main__":
    process_wesad()
