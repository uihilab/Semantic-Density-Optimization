import json
from openai import OpenAI
from collections import defaultdict
import time

# Initialize OpenAI client
client = OpenAI()

# Read test data
test_data = []
with open('goemotions_test.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        test_data.append(json.loads(line))

print(f"Loaded {len(test_data)} test samples")

# Extract unique emotions from test set
emotions_in_test = set()
for item in test_data:
    system_content = item['messages'][0]['content']
    emotion = system_content.split('emotion: ')[1].rstrip('.')
    emotions_in_test.add(emotion)

emotions_list = sorted(list(emotions_in_test))
print(f"\nEmotions in test set ({len(emotions_list)}):")
print(", ".join(emotions_list))

# Create emotion classification prompt
emotions_str = ", ".join(emotions_list)

# Store results
results = []
correct = 0
total = 0

# Track token usage
total_input_tokens = 0
total_output_tokens = 0
total_tokens = 0

print(f"\nStarting evaluation with GPT-5.2...")
print("=" * 80)

# Process each test sample
for idx, item in enumerate(test_data):
    # Extract ground truth
    system_content = item['messages'][0]['content']
    ground_truth = system_content.split('emotion: ')[1].rstrip('.')
    
    # Extract text to classify
    text = item['messages'][1]['content']
    
    # Create classification prompt
    prompt = f"""You are an emotion classifier. Your task is to classify the emotion expressed in text.

Available emotions (choose exactly ONE):
{emotions_str}

Text to classify: "{text}"

Instructions:
- Analyze the emotional tone and sentiment of the text
- Select the single most appropriate emotion from the list above
- Respond with ONLY the emotion name (lowercase, no punctuation)

Emotion:"""

    try:
        # Call GPT-5.2 API using Responses API
        response = client.responses.create(
            model="gpt-5.2",
            input=prompt,
            reasoning={
                "effort": "none"  # Using minimal reasoning for classification task
            },
            text={
                "verbosity": "low"  # We only need the emotion name
            }
        )
        
        # Extract predicted emotion
        predicted_emotion = response.output[0].content[0].text.strip().lower()

        # Track token usage
        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens
        total_tokens += response.usage.total_tokens
        
        # Check if prediction is correct
        is_correct = predicted_emotion == ground_truth.lower()
        
        if is_correct:
            correct += 1
        
        total += 1
        
        # Store result
        results.append({
            "text": text,
            "ground_truth": ground_truth,
            "predicted": predicted_emotion,
            "correct": is_correct
        })
        
        # Print progress
        if (idx + 1) % 10 == 0:
            current_accuracy = (correct / total) * 100
            print(f"Processed {idx + 1}/{len(test_data)} | Accuracy: {current_accuracy:.2f}%")
        
        # Rate limiting - adjust as needed
        time.sleep(0.1)
        
    except Exception as e:
        print(f"Error processing sample {idx + 1}: {str(e)}")
        results.append({
            "text": text,
            "ground_truth": ground_truth,
            "predicted": "ERROR",
            "correct": False,
            "error": str(e)
        })
        total += 1

# Calculate final metrics
accuracy = (correct / total) * 100 if total > 0 else 0


print("\n" + "=" * 80)
print(f"EVALUATION COMPLETE")
print("=" * 80)
print(f"Total samples: {total}")
print(f"Correct predictions: {correct}")
print(f"Incorrect predictions: {total - correct}")
print(f"Overall Accuracy: {accuracy:.2f}%")

print("\n" + "=" * 80)
print("TOKEN USAGE STATISTICS")
print("=" * 80)
print(f"Total input tokens:  {total_input_tokens:,}")
print(f"Total output tokens: {total_output_tokens:,}")
print(f"Total tokens:        {total_tokens:,}")
print(f"Avg tokens per sample: {total_tokens / total:.1f}")
print(f"Avg input per sample:  {total_input_tokens / total:.1f}")
print(f"Avg output per sample: {total_output_tokens / total:.1f}")

print("\n" + "=" * 80)

# Calculate per-emotion accuracy
emotion_stats = defaultdict(lambda: {"correct": 0, "total": 0})
for result in results:
    if result["predicted"] != "ERROR":
        gt = result["ground_truth"]
        emotion_stats[gt]["total"] += 1
        if result["correct"]:
            emotion_stats[gt]["correct"] += 1


print("\n" + "=" * 80)
print("PER-EMOTION ACCURACY")
print("=" * 80)
for emotion in sorted(emotion_stats.keys()):
    stats = emotion_stats[emotion]
    emotion_acc = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
    print(f"{emotion:20s}: {stats['correct']:4d}/{stats['total']:4d} = {emotion_acc:6.2f}%")

# Save detailed results
output_file = "gpt52_emotion_evaluation_results.json"
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump({
        "model": "gpt-5.2",
        "total_samples": total,
        "correct_predictions": correct,
        "accuracy": accuracy,
        "per_emotion_accuracy": {
            emotion: {
                "correct": stats["correct"],
                "total": stats["total"],
                "accuracy": (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
            }
            for emotion, stats in emotion_stats.items()
        },
        "detailed_results": results
    }, f, indent=2)

print(f"\nDetailed results saved to: {output_file}")

# Create confusion matrix data
confusion = defaultdict(lambda: defaultdict(int))
for result in results:
    if result["predicted"] != "ERROR":
        confusion[result["ground_truth"]][result["predicted"]] += 1

# Save confusion matrix
confusion_file = "confusion_matrix.json"
with open(confusion_file, 'w', encoding='utf-8') as f:
    json.dump(dict(confusion), f, indent=2)

print(f"Confusion matrix saved to: {confusion_file}")

# Show most common misclassifications
print("\n" + "=" * 80)
print("TOP 10 MISCLASSIFICATIONS")
print("=" * 80)
misclassifications = []
for gt in confusion:
    for pred in confusion[gt]:
        if gt != pred:
            misclassifications.append((confusion[gt][pred], gt, pred))

misclassifications.sort(reverse=True)
for count, gt, pred in misclassifications[:10]:
    print(f"{count:4d} times: {gt:15s} -> {pred:15s}")