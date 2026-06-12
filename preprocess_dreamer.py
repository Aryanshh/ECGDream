import scipy.io
import pandas as pd
import numpy as np
import neurokit2 as nk
import os

def process_dreamer(mat_filepath="C:\\Users\\aryan\\Downloads\\DREAMER.mat", output_csv="data/dreamer_dataset.csv"):
    print(f"Loading DREAMER from {mat_filepath}...")
    try:
        mat = scipy.io.loadmat(mat_filepath)
        dreamer = mat['DREAMER'][0, 0]
        data = dreamer['Data'][0]
        records = []
        fs = 256 # DREAMER ECG sampling rate
        
        print(f"Found {len(data)} participants. Processing...")
        
        for p_idx, participant in enumerate(data):
            # Keys are top-level: ScoreValence, ScoreArousal
            valences = participant['ScoreValence'].flatten() 
            arousals = participant['ScoreArousal'].flatten()
            
            # ECG -> stimuli
            stimuli_ecg = participant['ECG']['stimuli'][0,0].flatten() if 'stimuli' in participant['ECG'].dtype.names else participant['ECG'][0,0]['stimuli'][0,0].flatten()
            
            for trial_idx, (valence, arousal) in enumerate(zip(valences, arousals)):
                ecg_data = stimuli_ecg[trial_idx][:, 0] # Using channel 0
                
                epoch_len = 30
                epoch_samples = epoch_len * fs
                num_epochs = len(ecg_data) // epoch_samples
                
                if num_epochs == 0:
                    continue
                
                try:
                    ecg_cleaned = nk.ecg_clean(ecg_data, sampling_rate=fs, method="neurokit")
                    _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
                    rpeaks = info['ECG_R_Peaks']
                    
                    for epoch in range(num_epochs):
                        start_idx = epoch * epoch_samples
                        end_idx = start_idx + epoch_samples
                        epoch_rpeaks = rpeaks[(rpeaks >= start_idx) & (rpeaks < end_idx)]
                        
                        rr_intervals = np.diff(epoch_rpeaks) / fs * 1000
                        if len(rr_intervals) < 2:
                            continue
                            
                        mean_rr = np.mean(rr_intervals)
                        sdnn = np.std(rr_intervals, ddof=1)
                        rmssd = np.sqrt(np.mean(np.diff(rr_intervals)**2))
                        lf_hf_proxy = sdnn / rmssd if rmssd > 0 else 1.0
                        
                        records.append({
                            'participant': p_idx+1,
                            'trial': trial_idx+1,
                            'epoch': epoch,
                            'MeanRR': mean_rr,
                            'SDNN': sdnn,
                            'RMSSD': rmssd,
                            'LF_HF': lf_hf_proxy,
                            'Valence': valence,
                            'Arousal': arousal
                        })
                except Exception as e:
                    pass
        
        df = pd.DataFrame(records)
        df.to_csv(output_csv, index=False)
        print(f"Successfully processed DREAMER into {len(df)} epochs -> {output_csv}")
        
    except Exception as e:
        print(f"Critical error loading DREAMER dataset: {e}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    process_dreamer()
