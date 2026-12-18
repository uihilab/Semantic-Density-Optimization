import pandas as pd
from transformers import pipeline
from tqdm import tqdm
import json
from collections import defaultdict
import numpy as np

# Load the RoBERTa GoEmotions model
print("Loading RoBERTa model...")
classifier = pipeline(
    "text-classification",
    model="SamLowe/roberta-base-go_emotions",
    top_k=None,  # Return all 28 emotions with scores
    device=0  # Use GPU if available, -1 for CPU
)

# Load your synthetic dataset
print("Loading synthetic dataset...")
df = pd.read_csv('synthetic_dataset_10k_with_responses.csv')

print(f"Total samples: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Initialize results storage
results = []
emotion_stats = defaultdict(lambda: {'TP': 0, 'FP': 0, 'FN': 0, 'TN': 0})

# Process each sample
print("\nRunning RoBERTa classification...")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    text = row['Model_Response']
    actual_emotion = row['Emotion'].lower()
    
    # Get RoBERTa predictions
    predictions = classifier(text)[0]
    
    # Find top predicted emotion
    top_pred = max(predictions, key=lambda x: x['score'])
    predicted_emotion = top_pred['label']
    confidence = top_pred['score']
    
    # Get all scores as dict
    all_scores = {pred['label']: pred['score'] for pred in predictions}
    
    # Check if correct
    is_hit = (predicted_emotion == actual_emotion)
    
    # Update TP, FP, FN, TN for all emotions
    all_emotions = set(df['Emotion'].str.lower().unique())
    for emotion in all_emotions:
        if predicted_emotion == emotion and actual_emotion == emotion:
            emotion_stats[emotion]['TP'] += 1
        elif predicted_emotion == emotion and actual_emotion != emotion:
            emotion_stats[emotion]['FP'] += 1
        elif predicted_emotion != emotion and actual_emotion == emotion:
            emotion_stats[emotion]['FN'] += 1
        else:
            emotion_stats[emotion]['TN'] += 1
    
    # Store result
    results.append({
        'row_id': row['ID'],
        'text': text,
        'actual_emotion': actual_emotion,
        'predicted_emotion': predicted_emotion,
        'confidence': confidence,
        'is_hit': is_hit,
        'all_scores': all_scores
    })

# Calculate overall accuracy
total = len(results)
hits = sum(1 for r in results if r['is_hit'])
accuracy = (hits / total) * 100

print(f"\n{'='*60}")
print("ROBERTA EVALUATION RESULTS")
print(f"{'='*60}")
print(f"Total Samples: {total}")
print(f"Hits: {hits}")
print(f"Misses: {total - hits}")
print(f"Accuracy: {accuracy:.2f}%")

# Calculate per-emotion metrics
print(f"\n{'='*60}")
print("PER-EMOTION METRICS")
print(f"{'='*60}")

per_emotion_results = []
for emotion in sorted(emotion_stats.keys()):
    stats = emotion_stats[emotion]
    TP = stats['TP']
    FP = stats['FP']
    FN = stats['FN']
    
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    support = TP + FN
    
    per_emotion_results.append({
        'Emotion': emotion.capitalize(),
        'Support': support,
        'Hits': TP,
        'Precision': f"{precision:.4f}",
        'Recall': f"{recall:.4f}",
        'F1-Score': f"{f1:.4f}"
    })
    
    print(f"{emotion.capitalize():15} | Support: {support:3} | Hits: {TP:3} | P: {precision:.4f} | R: {recall:.4f} | F1: {f1:.4f}")

# Calculate macro averages
precisions = [float(r['Precision']) for r in per_emotion_results]
recalls = [float(r['Recall']) for r in per_emotion_results]
f1s = [float(r['F1-Score']) for r in per_emotion_results]

macro_precision = np.mean(precisions)
macro_recall = np.mean(recalls)
macro_f1 = np.mean(f1s)

print(f"\n{'='*60}")
print(f"Macro-Precision: {macro_precision:.4f}")
print(f"Macro-Recall:    {macro_recall:.4f}")
print(f"Macro-F1:        {macro_f1:.4f}")

# Save results
output_data = {
    'summary': {
        'total': total,
        'hits': hits,
        'misses': total - hits,
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'model': 'SamLowe/roberta-base-go_emotions'
    },
    'per_emotion': per_emotion_results,
    'detailed_results': results
}

with open('roberta_evaluation_results.json', 'w', encoding='utf-8') as f:
    json.dump(output_data, f, indent=2)

print(f"\n✓ Results saved to 'roberta_evaluation_results.json'")

# Create comparison table
print(f"\n{'='*60}")
print("QUICK COMPARISON")
print(f"{'='*60}")
print(f"RoBERTa Supervised:     {accuracy:.2f}% accuracy, {macro_f1:.4f} macro-F1")
print(f"Your Semantic Method:   71.61% accuracy, 0.6831 macro-F1")
print(f"Difference:            {71.61 - accuracy:+.2f}pp accuracy, {0.6831 - macro_f1:+.4f} macro-F1")