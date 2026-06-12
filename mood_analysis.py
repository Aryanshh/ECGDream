import numpy as np

def calculate_mood(hrv_metrics, sleep_stage):
    """
    Map HRV and Sleep Stage to Mood (Valence, Arousal).
    Valence: 0 (Negative) to 1 (Positive)
    Arousal: 0 (Low) to 1 (High)
    """
    rmssd = hrv_metrics.get('RMSSD', 30) # Default 30ms if missing
    lf_hf = hrv_metrics.get('LF_HF', 1.0) # Default 1.0 if missing
    
    # Normalize (approximate ranges)
    # RMSSD: 10-100ms
    norm_rmssd = np.clip((rmssd - 10) / 90, 0, 1)
    
    # LF/HF: 0.5-5.0
    norm_lf_hf = np.clip((lf_hf - 0.5) / 4.5, 0, 1)
    
    # Base mood on sleep stage
    base_valence = 0.5
    base_arousal = 0.2
    
    if sleep_stage == 'R': # REM
        base_valence = 0.6 
        base_arousal = 0.8 
    elif sleep_stage in ['3', '4', 'N3']: # Deep Sleep
        base_valence = 0.8 
        base_arousal = 0.1 
    elif sleep_stage in ['1', '2', 'N1', 'N2']: # Light Sleep
        base_valence = 0.5
        base_arousal = 0.3
    elif sleep_stage == 'W': # Wake
        base_valence = 0.5
        base_arousal = 0.6
        
    # Adjust with HRV
    # High RMSSD -> Higher Valence (Relaxed)
    valence = base_valence + 0.3 * (norm_rmssd - 0.5)
    
    # High LF/HF -> Higher Arousal (Stress/Excitement)
    arousal = base_arousal + 0.3 * (norm_lf_hf - 0.5)
    
    return np.clip(valence, 0, 1), np.clip(arousal, 0, 1)

def get_dream_prompt(valence, arousal, sleep_stage):
    """
    Generate a descriptive prompt for image generation based on mood and sleep stage.
    """
    prompt = ""
    
    if sleep_stage == 'R':
        prompt += "A vivid, surreal dreamscape. "
        if arousal > 0.7:
            if valence > 0.5:
                prompt += "Flying through a colorful, futuristic city with neon lights and fast-moving clouds. "
            else:
                prompt += "A stormy, chaotic ocean with towering waves and lightning. "
        else:
            prompt += "Floating through a strange, zero-gravity garden with impossible geometry. "
            
    elif sleep_stage in ['3', '4', 'N3']:
        prompt += "A deep, restorative vision. "
        if valence > 0.7:
            prompt += "A calm, bioluminescent underwater scene with gentle currents. "
        else:
            prompt += "A quiet, dark forest at midnight with slowly drifting fog. "
            
    elif sleep_stage in ['1', '2', 'N1', 'N2']:
        prompt += "A light, drifting thought. "
        if arousal > 0.5:
            prompt += "Walking through a busy marketplace with many faces passing by. "
        else:
            prompt += "Sitting on a park bench watching leaves fall in autumn. "
            
    elif sleep_stage == 'W':
        prompt += "Awake and alert. "
        prompt += "A bright, clear workspace with organized geometric shapes. "
    
    else:
        prompt += "An abstract representation of consciousness. "
        
    # Add style modifiers based on mood
    if valence > 0.6:
        prompt += "Warm lighting, soft textures, harmonious colors."
    else:
        prompt += "Cool lighting, sharp contrasts, dissonant colors."
        
    return prompt

if __name__ == "__main__":
    # Test cases
    print(f"Deep Sleep, Calm: {get_dream_prompt(0.9, 0.1, '3')}")
    print(f"REM, Intense: {get_dream_prompt(0.4, 0.9, 'R')}")
