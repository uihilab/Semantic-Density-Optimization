import pandas as pd

# Load the dataset
input_file = 'goemotions_1.csv'
output_file = 'goemotions_single_label_clear.csv'

df = pd.read_csv(input_file)

# Define the list of emotion columns
emotion_cols = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
    'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]

# Calculate the sum of emotions for each row
row_emotion_counts = df[emotion_cols].sum(axis=1)

# Apply filters:
# 1. Emotion count must be <= 1 (remove multiple emotions)
# 2. example_very_unclear must be False (remove unclear responses)
df_filtered = df[
    (row_emotion_counts <= 1) & 
    (df['example_very_unclear'] == False)
]

# Save the filtered dataset
df_filtered.to_csv(output_file, index=False)

print(f"Original shape: {df.shape}")
print(f"Filtered shape: {df_filtered.shape}")
print(f"Saved filtered data to {output_file}")