import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_mood(csv_file):
    df = pd.read_csv(csv_file)
    
    # Map sleep stages to numerical values for plotting
    stage_map = {'W': 0, 'R': 1, 'N1': 2, 'N2': 3, 'N3': 4, '1': 2, '2': 3, '3': 4, '4': 4}
    df['stage_num'] = df['sleep_stage'].map(stage_map)
    
    # Create time axis (assuming 30s epochs)
    df['Time (min)'] = df['epoch'] * 0.5
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # 1. Hypnogram
    sns.lineplot(data=df, x='Time (min)', y='stage_num', ax=axes[0], drawstyle='steps-post', marker='o')
    axes[0].set_yticks([0, 1, 2, 3, 4])
    axes[0].set_yticklabels(['Wake', 'REM', 'N1', 'N2', 'N3'])
    axes[0].invert_yaxis()
    axes[0].set_title('Sleep Hypnogram')
    axes[0].grid(True)
    
    # 2. Mood (Valence & Arousal)
    sns.lineplot(data=df, x='Time (min)', y='valence', ax=axes[1], label='Valence (Positivity)', color='orange')
    sns.lineplot(data=df, x='Time (min)', y='arousal', ax=axes[1], label='Arousal (Intensity)', color='purple')
    axes[1].set_ylim(0, 1)
    axes[1].set_title('Mood Dynamics')
    axes[1].grid(True)
    axes[1].legend()
    
    # 3. Dream Prompt Complexity (Estimate based on length or variety)
    # Or just feature (HRV proxy if available in df, otherwise just mood)
    # Let's plot "Dream Intensity" = Arousal * Valence?
    df['intensity'] = df['valence'] * df['arousal']
    sns.barplot(data=df, x='Time (min)', y='intensity', ax=axes[2], color='cyan', alpha=0.6)
    axes[2].set_title('Dream Intensity')
    
    plt.tight_layout()
    plt.savefig('mood_plot.png')
    print("Plot saved to mood_plot.png")

if __name__ == "__main__":
    plot_mood('dream_prompts.csv')
