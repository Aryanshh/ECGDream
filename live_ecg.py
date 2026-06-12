import serial
import time
import collections
import numpy as np
import pandas as pd
import neurokit2 as nk
import joblib
from preprocess import calculate_hrv_metrics
from mood_analysis import calculate_mood, get_dream_prompt

# --- Config ---
# Adjust COM port as needed. On Windows often COM3, on Linux /dev/ttyUSB0
SERIAL_PORT = 'COM3' 
BAUD_RATE = 115200
BUFFER_SIZE = 3000 # 30 seconds at ~100Hz? Adjust based on Arduino loop
fs = 100 # Rough sampling rate to guide peak detection

# Load Model
MODEL_PATH = 'sleep_stage_model.pkl'
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Model not found. Please train the model first or use dummy predictions.")
    model = None

# --- Helpers ---

def process_buffer(buffer):
    """Process a chunk of raw ECG data."""
    if len(buffer) < BUFFER_SIZE:
        return None
    
    ecg_signal = np.array(buffer)
    
    # Clean signal
    try:
        ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=FS, method="neurokit")
        _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=FS)
        rpeaks = info['ECG_R_Peaks']
    except Exception as e:
        print(f"Error processing signal: {e}")
        return None
        
    if len(rpeaks) < 2:
        return None
        
    # Calculate HRV features
    hrv = calculate_hrv_metrics(rpeaks, FS)
    return hrv

def predict_state(hrv):
    """Predict sleep stage and mood from HRV features."""
    if model:
        # Create DataFrame for prediction
        X = pd.DataFrame([hrv])[['RMSSD', 'SDNN', 'MeanRR', 'LF_HF']].fillna(0)
        sleep_stage = model.predict(X)[0]
    else:
        # Dummy logic based on HRV if no model
        if hrv['RMSSD'] > 50:
            sleep_stage = 'N3' # High HRV -> Deep Sleep/Relaxed
        elif hrv['LF_HF'] > 2.0:
            sleep_stage = 'R' # High LF/HF -> REM/Stressed
        else:
            sleep_stage = 'W' # Baseline -> Awake
            
    # Calculate Mood
    valence, arousal = calculate_mood(hrv, sleep_stage)
    
    return sleep_stage, valence, arousal

# --- Main Loop ---

def start_capture():
    print(f"Connecting to {SERIAL_PORT} at {BAUD_RATE}...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("Connected.")
    except serial.SerialException as e:
        print(f"Failed to connect: {e}")
        print("Please check your COM port and connections.")
        return

    buffer = collections.deque(maxlen=BUFFER_SIZE)
    last_process_time = time.time()
    
    print("Streaming data... (Press Ctrl+C to stop)")
    try:
        while True:
            if ser.in_waiting:
                try:
                    line = ser.readline().decode('utf-8').strip()
                    if line == '!':
                        print(" Leads Off / Noise Detected!", end='\r')
                        continue
                        
                    val = int(line)
                    buffer.append(val)
                except ValueError:
                    continue # Skip bad data
                except Exception as e:
                    print(f"Read error: {e}")
                    continue
            
            # Process every 10 seconds? Or continuous rolling?
            # Let's process every 30s epoch for stability, or update every 10s
            if time.time() - last_process_time > 10:
                if len(buffer) >= BUFFER_SIZE:
                    print("\nProcessing Epoch...")
                    hrv = process_buffer(list(buffer))
                    
                    if hrv:
                        print(f"HRV detected: RMSSD={hrv['RMSSD']:.1f}ms, SDNN={hrv['SDNN']:.1f}ms")
                        
                        stage, valence, arousal = predict_state(hrv)
                        print(f"Predicted State: {stage} | Valence: {valence:.2f}, Arousal: {arousal:.2f}")
                        
                        prompt = get_dream_prompt(valence, arousal, stage)
                        print(f"Dream Prompt: {prompt}")
                        
                        # Generate Image Trigger
                        # Only trigger if significant change or sufficient time passed?
                        # For demo, just printing the prompt is safer. 
                        # Uncomment to enable live generation (WARNING: QUOTA USAGE)
                        # from main import generate_image_tool_call_placeholder
                        # generate_image(...)
                    else:
                        print("Buffer processed but no valid heartbeats found.")
                        
                    last_process_time = time.time()
                else:
                    print(f"Buffer filling: {len(buffer)}/{BUFFER_SIZE} samples", end='\r')
                    
            time.sleep(0.001) # Small sleep to prevent CPU hogging

    except KeyboardInterrupt:
        print("\nStopping...")
        ser.close()
        print("Disconnected.")

if __name__ == "__main__":
    start_capture()
