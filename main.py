import os
import pandas as pd
import joblib
from download_data import download_slpdb
from preprocess import load_data, process_ecg
# from train_model import train_model # Will use later
from dream_gen import generate_dreams

def main():
    # 1. check and download data
    data_dir = 'data'
    record_name = 'slp01a'
    record_path = os.path.join(data_dir, record_name)
    
    if not os.path.exists(record_path + '.dat'):
        print(f"Data not found at {record_path}. Downloading...")
        download_slpdb()
    
    # 2. Load and Preprocess
    print("Loading data...")
    # Load 1 hour of data (assuming 250Hz fs -> 900000 samples)
    # This is to speed up processing for demonstration
    record, annotation = load_data(record_path, sampto=900000)
    if not record:
        print("Failed to load record.")
        return

    print("Processing ECG signal...")
    # This returns global R-peaks and global HRV for now
    rpeaks, global_hrv = process_ecg(record)
    
    print(f"Global HRV: {global_hrv}")
    
    # Extract features per epoch (and get labels)
    print("Extracting features per epoch...")
    from preprocess import extract_features_from_record
    features_df = extract_features_from_record(record, annotation)
    
    print(f"Extracted features for {len(features_df)} epochs.")
    print(features_df['label'].value_counts())
    
    # Save dataset for training
    features_df.to_csv('dataset.csv', index=False)
    print("Dataset saved to dataset.csv")

    # TODO: Train model on this dataset (if labels exist)
    # Check if we have valid labels
    valid_labels = features_df[features_df['label'] != 'Unknown']
    if len(valid_labels) > 0:
        print("Validating labels found. Training model...")
        from train_model import train_model
        
        # Filter for relevant labels only (W, R, 1, 2, 3, 4)
        valid_df = valid_labels[valid_labels['label'].isin(['W', '1', '2', '3', '4', 'R'])]
        if len(valid_df) > 10: # Minimum data to train
            X = valid_df[['RMSSD', 'SDNN', 'MeanRR', 'LF_HF']].fillna(0) # Simple imputation
            y = valid_df['label']
            
            model = train_model(X, y)
            joblib.dump(model, 'sleep_stage_model.pkl')
            
            # Predict on all data (including unknown or future) for dream generation
            # Impute NaNs in features
            X_all = features_df[['RMSSD', 'SDNN', 'MeanRR', 'LF_HF']].fillna(0)
            predictions = model.predict(X_all)
        else:
            print("Not enough labeled data for training. Using dummy predictions.")
            predictions = ['W'] * len(features_df)
    else:
        print("No labels found. Using dummy predictions.")
        import numpy as np
        predictions = np.random.choice(['W', 'N1', 'N2', 'N3', 'R'], size=len(features_df))


    
    # 3. Generate Dream Prompts
    print("Generating Dream Prompts...")
    dreams_df = generate_dreams(features_df, predictions)
    
    print("\nGenerated Dreams:")
    print(dreams_df[['epoch', 'sleep_stage', 'prompt']])
    
    # Save prompts
    dreams_df.to_csv('dream_prompts.csv', index=False)
    print("Prompts saved to dream_prompts.csv")

if __name__ == "__main__":
    main()
