from mood_analysis import calculate_mood, get_dream_prompt
import pandas as pd

def generate_dreams(features_df, predictions):
    """
    Generate dream prompts for each epoch based on features and predicted sleep stage.
    """
    prompts = []
    
    # Iterate through rows and predictions
    # Ensure they match in length
    if len(features_df) != len(predictions):
        print("Warning: Features and predictions length mismatch.")
        min_len = min(len(features_df), len(predictions))
        features_df = features_df.iloc[:min_len]
        predictions = predictions[:min_len]
    
    for i, (idx, row) in enumerate(features_df.iterrows()):
        sleep_stage = predictions[i]
        
        # Calculate mood
        valence, arousal = calculate_mood(row.to_dict(), sleep_stage)
        
        # Generate prompt
        prompt = get_dream_prompt(valence, arousal, sleep_stage)
        prompts.append({
            'epoch': i,
            'sleep_stage': sleep_stage,
            'valence': round(valence, 2),
            'arousal': round(arousal, 2),
            'prompt': prompt
        })
        
    return pd.DataFrame(prompts)

if __name__ == "__main__":
    # Test with dummy data
    features = pd.DataFrame([
        {'RMSSD': 50, 'LF_HF': 2.0}, # Moderate stress
        {'RMSSD': 80, 'LF_HF': 0.5}, # Relaxed, high parasympathetic
        {'RMSSD': 20, 'LF_HF': 4.0}  # High stress/excitement
    ])
    predictions = ['W', '3', 'R']
    
    dreams = generate_dreams(features, predictions)
    print(dreams[['sleep_stage', 'valence', 'arousal', 'prompt']])
