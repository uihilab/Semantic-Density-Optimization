import pandas as pd
import json

# Load the dataset
input_file = 'goemotions_single_label_clear.csv'
df = pd.read_csv(input_file)

# Define the list of emotion columns
emotion_cols = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
    'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]

# Group sentences by emotion
emotion_sentences = {}

for emotion in emotion_cols:
    # Get all texts where this emotion is 1
    emotion_df = df[df[emotion] == 1]
    sentences = emotion_df['text'].tolist()
    emotion_sentences[emotion] = sentences
    print(f"{emotion}: {len(sentences)} sentences")

# Save to JSON
with open('emotions_with_sentences.json', 'w', encoding='utf-8') as f:
    json.dump(emotion_sentences, f, indent=2, ensure_ascii=False)

print("\nSaved to emotions_with_sentences.json")

# Also save as a more readable text file
with open('emotions_with_sentences.txt', 'w', encoding='utf-8') as f:
    for emotion, sentences in emotion_sentences.items():
        f.write(f"\n{'='*60}\n")
        f.write(f"EMOTION: {emotion.upper()}\n")
        f.write(f"Total sentences: {len(sentences)}\n")
        f.write(f"{'='*60}\n\n")
        
        for i, sentence in enumerate(sentences, 1):
            f.write(f"{i}. {sentence}\n")
        
        f.write("\n")

print("Also saved to emotions_with_sentences.txt")

# Print sample for each emotion
print("\n" + "="*60)
print("SAMPLE OUTPUT (first 3 sentences per emotion)")
print("="*60)

for emotion in emotion_cols:
    sentences = emotion_sentences[emotion]
    print(f"\n{emotion.upper()} ({len(sentences)} total):")
    for i, sentence in enumerate(sentences[:3], 1):
        print(f"  {i}. {sentence}")
    if len(sentences) > 3:
        print(f"  ... and {len(sentences) - 3} more")