import pandas as pd
import re
import json

# 1. Load the dataset
# Ensure 'goemotions_single_label_clear.csv' is in the same directory
input_file = 'goemotions_single_label_clear.csv'
output_file = 'goemotions_clean_instruct.jsonl'

print(f"Loading data from {input_file}...")
df = pd.read_csv(input_file)

# ---------------------------------------------------------
# Step 2: Define Text Cleaning Functions
# ---------------------------------------------------------

def clean_reddit_text(text):
    """
    Removes Reddit-specific formatting, artifacts, and noise.
    """
    # 1. Remove quotes (lines starting with >)
    lines = text.split('\n')
    lines = [line for line in lines if not line.strip().startswith('>')]
    text = ' '.join(lines)
    
    # 2. Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    
    # 3. Remove Reddit placeholders and tags
    text = re.sub(r'\[NAME\]', '', text)
    text = re.sub(r'\[deleted\]', '', text)
    text = re.sub(r'\[removed\]', '', text)
    
    # 4. Remove subreddit/user references (r/..., u/...)
    text = re.sub(r'r/[A-Za-z0-9_]+', '', text)
    text = re.sub(r'u/[A-Za-z0-9_]+', '', text)
    
    # 5. Remove sarcasm tag and common reddit edit markers
    text = re.sub(r'/s\b', '', text)
    text = re.sub(r'Edit:', '', text, flags=re.IGNORECASE)
    
    # 6. Remove Markdown characters (*, ^, ~, #, `)
    text = re.sub(r'[\*\^\~#`]', '', text)
    
    # 7. Remove non-ascii characters (emojis, etc.)
    text = text.encode('ascii', 'ignore').decode('ascii')
    
    # 8. Clean up whitespace (multiple spaces to one)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 9. Capitalize first letter if it became lowercase due to removal
    if text and text[0].islower():
         text = text[0].upper() + text[1:]
         
    return text

# Additional Reddit-specific keyword filtering
reddit_keywords = [
    'karma', 'upvote', 'downvote', 'cake day', 'cakeday', 
    'repost', 'edit:', 'gold', 'silver', 'plat', 'reddit', 'sub', 'mod '
]

def has_reddit_keyword(text):
    """
    Returns True if the text contains Reddit-specific jargon.
    """
    text_lower = text.lower()
    for kw in reddit_keywords:
        # Check for whole words or specific phrases using simple boundary check
        if f" {kw} " in f" {text_lower} ": 
            return True
    return False

# ---------------------------------------------------------
# Step 3: Apply Cleaning and Filtering
# ---------------------------------------------------------

print("Cleaning text...")
df['cleaned_text'] = df['text'].apply(clean_reddit_text)

# Filter 1: Remove empty strings and very short texts (<= 10 chars)
df_clean = df[df['cleaned_text'].str.len() > 10].copy()

# Filter 2: Remove rows containing Reddit keywords
print("Filtering Reddit keywords...")
df_clean_v2 = df_clean[~df_clean['cleaned_text'].apply(has_reddit_keyword)].copy()

print(f"Original size: {len(df)}")
print(f"Final size: {len(df_clean_v2)} (Removed {len(df) - len(df_clean_v2)} rows)")

# ---------------------------------------------------------
# Step 4: Convert to JSONL Format
# ---------------------------------------------------------

# Define emotion columns
emotion_cols = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
    'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]

def get_emotion(row):
    """Returns the active emotion label for the row."""
    for col in emotion_cols:
        if row[col] == 1:
            return col
    return "neutral"

dataset_rows = []

print("Constructing JSONL data...")
for _, row in df_clean_v2.iterrows():
    emotion = get_emotion(row)
    text = row['cleaned_text']
    topic = row['subreddit']
    
    # Make topic more readable (e.g., "AskReddit" -> "Ask Reddit")
    readable_topic = re.sub(r'([a-z])([A-Z])', r'\1 \2', topic) 
    readable_topic = readable_topic.replace('_', ' ')
    
    # Construct the instruction format
    entry = {
        "messages": [
            {
                "role": "system", 
                "content": f"You are an assistant that responds with the following emotion: {emotion}."
            },
            {
                "role": "user", 
                "content": f"What are your thoughts on {readable_topic}?"
            },
            {
                "role": "assistant", 
                "content": text
            }
        ]
    }
    dataset_rows.append(entry)

# ---------------------------------------------------------
# Step 5: Save Output
# ---------------------------------------------------------

print(f"Saving to {output_file}...")
with open(output_file, 'w') as f:
    for item in dataset_rows:
        f.write(json.dumps(item) + "\n")

print("Done! Example entry:")
print(json.dumps(dataset_rows[0], indent=2))