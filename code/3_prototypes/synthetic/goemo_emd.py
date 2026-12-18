import json
import numpy as np
from openai import OpenAI
import os
from typing import Dict, List

def load_emotion_keywords(filepath: str) -> Dict[str, List[str]]:
    """Load emotion keywords from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_embedding(client: OpenAI, text: str, model: str = "text-embedding-3-large") -> List[float]:
    """Get embedding for a single text."""
    response = client.embeddings.create(model=model, input=text)
    return response.data[0].embedding

def create_emotion_embeddings(client: OpenAI, emotion_keywords: Dict[str, List[str]]) -> Dict:
    """Create embeddings for each emotion by combining all keywords into a single string."""
    emotion_embeddings = {}
    
    for emotion, keywords in emotion_keywords.items():
        print(f"Processing {emotion} ({len(keywords)} keywords)...")
        
        combined_text = ", ".join(keywords)
        embedding = get_embedding(client, combined_text)
        
        emotion_embeddings[emotion] = {
            'embedding': embedding,
            'keywords': keywords,
            'keyword_count': len(keywords)
        }
        
        print(f"  Embedding dimension: {len(embedding)}")
    
    return emotion_embeddings

def save_embeddings(emotion_embeddings: Dict, output_dir: str = "compareembed", prefix: str = "goemotions"):
    """Save embeddings in multiple formats."""
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON format
    json_file = os.path.join(output_dir, f'{prefix}_New_emotion_embeddings.json')
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(emotion_embeddings, f, indent=2)
    print(f"Saved embeddings to: {json_file}")
    
    # Save numpy format for faster loading
    np_embeddings = {
        emotion: np.array(data['embedding'])
        for emotion, data in emotion_embeddings.items()
    }
    
    npz_file = os.path.join(output_dir, f'{prefix}_New_emotion_embeddings.npz')
    np.savez(npz_file, **np_embeddings)
    print(f"Saved numpy embeddings to: {npz_file}")

def print_summary(emotion_embeddings: Dict):
    """Print summary of the embedding process."""
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total emotions processed: {len(emotion_embeddings)}")
    
    first_emotion = list(emotion_embeddings.keys())[0]
    embedding_dim = len(emotion_embeddings[first_emotion]['embedding'])
    print(f"Embedding dimension: {embedding_dim}")
    
    print(f"\nEmotion list:")
    for emotion in sorted(emotion_embeddings.keys()):
        keyword_count = emotion_embeddings[emotion]['keyword_count']
        print(f"  - {emotion}: {keyword_count} keywords")

def main():
    """Main execution function."""
    # Initialize OpenAI client
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    client = OpenAI(api_key=api_key)
    
    # Load emotion keywords
    input_file = 'New_emotion_keywords_extracted.json'
    print(f"Loading emotion keywords from {input_file}...")
    emotion_keywords = load_emotion_keywords(input_file)
    print(f"Loaded {len(emotion_keywords)} emotions\n")
    
    # Create embeddings
    emotion_embeddings = create_emotion_embeddings(client, emotion_keywords)
    
    # Save results
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    save_embeddings(emotion_embeddings, output_dir='compareembed', prefix='goemotions')
    
    # Print summary
    print_summary(emotion_embeddings)

if __name__ == "__main__":
    main()