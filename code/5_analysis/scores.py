import json
from collections import defaultdict
import pandas as pd
import numpy as np

# Load the file
file_path = 'gpt_final/evaluation_results.json'
with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Initialize stats
# We use a set to ensure we capture all possible emotions seen in data
all_emotions = set()
for result in data['results']:
    all_emotions.add(result['actual_emotion'])
    all_emotions.add(result['predicted_emotion'])

emotion_stats = {emotion: {
    'TP': 0, 
    'FP': 0, 
    'FN': 0, 
    'similarity_scores': [],
    'top_confusions': defaultdict(int)
} for emotion in all_emotions}

# Process results (Optimized: O(N) instead of O(N*M))
for result in data['results']:
    actual = result['actual_emotion']
    predicted = result['predicted_emotion']
    top_score = result['top_score']
    
    if actual == predicted:
        emotion_stats[actual]['TP'] += 1
        emotion_stats[actual]['similarity_scores'].append(top_score)
    else:
        emotion_stats[actual]['FN'] += 1      # Missed the actual emotion
        emotion_stats[predicted]['FP'] += 1   # Incorrectly predicted this emotion
        emotion_stats[actual]['top_confusions'][predicted] += 1

# Calculate metrics
results_list = []
for emotion in sorted(emotion_stats.keys()):
    stats = emotion_stats[emotion]
    TP = stats['TP']
    FP = stats['FP']
    FN = stats['FN']
    
    # Standard Metrics
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Support (Actual occurrences of this emotion)
    support = TP + FN 
    
    # Avg Confidence (for correct predictions only)
    avg_score = np.mean(stats['similarity_scores']) if stats['similarity_scores'] else 0
    
    # Top Confusion
    if stats['top_confusions']:
        top_confusion_key, count = max(stats['top_confusions'].items(), key=lambda x: x[1])
        top_confusion_str = f"{top_confusion_key} ({count})"
    else:
        top_confusion_str = "None"
    
    results_list.append({
        'Emotion': emotion.capitalize(),
        'Support': support,
        'Hits': TP,
        'Precision': f"{precision:.4f}",
        'Recall': f"{recall:.4f}",
        'F1-Score': f"{f1:.4f}",
        'Avg Confidence (Hits)': f"{avg_score:.4f}",
        'Top Confusion': top_confusion_str
    })

df = pd.DataFrame(results_list)

# Sort by F1-Score for better readability
df['F1_numeric'] = df['F1-Score'].astype(float)
df['Precision_numeric'] = df['Precision'].astype(float)
df['Recall_numeric'] = df['Recall'].astype(float)

df_sorted = df.sort_values('F1_numeric', ascending=False).drop(['F1_numeric', 'Precision_numeric', 'Recall_numeric'], axis=1)

# Calculate Macro Scores
macro_precision = df['Precision'].astype(float).mean()
macro_recall = df['Recall'].astype(float).mean()
macro_f1 = df['F1-Score'].astype(float).mean()

# Save to CSV (update output path)
output_path = 'gpt_final/per_emotion_metrics.csv'
df_sorted.to_csv(output_path, index=False)

print("="*120)
print(f"PER-EMOTION METRICS (Total Samples: {len(data['results'])})")
print("="*120)
print(df_sorted.to_string(index=False))

print("\n" + "="*120)
print("MACRO SCORES")
print("="*120)
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1-Score:  {macro_f1:.4f}")
print("="*120)
print(f"\nResults saved to: {output_path}")