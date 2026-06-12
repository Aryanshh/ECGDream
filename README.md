# ECG Dream Visualizer

An AI-powered system that transforms ECG signals into dream visualizations. This project captures heart rate variability (HRV) data, classifies sleep stages (Wake, REM, Deep Sleep), maps them to emotional states, and generates artistic "dreamscapes" using Generative AI.

## Project Structure

- **`main.py`**: The core pipeline. Downloads data, preprocesses it, trains the model, and generates dream prompts from local files.
- **`live_ecg.py`**: Real-time script for capturing data from an **AD8232 sensor**.
- **`ad8232_read.ino`**: Arduino firmware for the AD8232 sensor.
- **`preprocess.py`**: Signal processing logic (cleaning, R-peak detection, HRV extraction).
- **`mood_analysis.py`**: Logic mapping physiological features to emotional valence/arousal.
- **`train_model.py`**: Standalone script to retrain the sleep stage classifier.
- **`plot_mood.py`**: Visualizes the sleep hypnogram and mood dynamics.
- **`dream_gen.py`**: Helper for generating image prompts.

## Setup Instructions

### 1. Python Environment
This project requires Python 3.8+.
1.  Open this folder in **VS Code**.
2.  Open a terminal (`Ctrl+` `)`.
3.  Create and activate a virtual environment (already set up in `venv/` if provided, otherwise run):
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```
4.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### 2. Running with Offline Data
To see the system in action with sample sleep data:
```bash
python main.py
```
This will:
- Download sample data to `data/`.
- Train the model.
- Generate `dream_prompts.csv`.

To visualize the results:
```bash
python plot_mood.py
```
This saves `mood_plot.png`.

### 3. Running with Live Sensor (AD8232)
1.  **Hardware**: Connect AD8232 to Arduino (Output -> A0, 3.3V -> 3.3V, GND -> GND).
2.  **Arduino**: Upload `ad8232_read.ino` to your board using the Arduino IDE.
3.  **Config**: Edit `live_ecg.py` line 6 to match your Serial Port (e.g., `COM3`).
4.  **Run**:
    ```bash
    python live_ecg.py
    ```

## Requirements
- numpy, pandas, matplotlib, seaborn
- scikit-learn
- neurokit2
- pyserial
- wfdb
- joblib
