import json
import numpy as np
import pandas as pd
from openai import AsyncOpenAI
import os
from typing import Dict, Tuple
from tqdm import tqdm as tqdm_sync
from tqdm.asyncio import tqdm as tqdm_async
import asyncio
import time

def load_goemotions_embeddings(filepath: str = r'compareembed\goemotions_New_emotion_embeddings.json') -> Dict[str, np.ndarray]:
    """Load GoEmotions embeddings (combined string method)."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    embeddings = {}
    for emotion, content in data.items():
        embeddings[emotion] = np.array(content['embedding'])
    
    return embeddings

async def extract_emotion_keywords_async(client: AsyncOpenAI, text: str, emotion: str, model: str = "gpt-5.2", semaphore: asyncio.Semaphore = None) -> str:
    """Use GPT-5.2 to extract emotion-related keywords from text (async)."""
    prompt = f"""You are an expert emotion lexicon extractor.

Task: Given sentences labeled with the emotion "{emotion}", extract a HIGH-RECALL set of terms (single words + short multi-word phrases) that convey, evoke, or strongly correlate with "{emotion}", AND expand them with emotion-specific synonyms.

You MUST do TWO things:
1) Extract emotion-bearing words/phrases grounded in the sentences.
2) For each extracted item, add closely related synonyms/near-synonyms that fit "{emotion}" (even if those synonyms do not appear in the text), while staying faithful to the sentence meaning.

You MAY:
- Use synonyms or near-synonyms that are not literally present in the sentences, but only if they are clearly supported by the sentence meaning and match "{emotion}".
- Produce short multi-word phrases (2–4 words) such as "not good", "fed up with", "so proud", "can't believe it".
- Normalize casing to lowercase.

You MUST:
- Return ONLY a comma-separated list (no quotes, no bullets, no explanations).
- Keep items concise: single words or 2–4 word phrases.
- Prefer emotionally-informative terms over generic content.
- Avoid hallucinating unrelated vocabulary.

Selection guidance (maximize recall):
Include as many emotion-bearing signals as possible, including:
- emotion adjectives/verbs/nouns (e.g., furious, hate, grief)
- evaluative polarity phrases (e.g., not good, so happy, totally worth it)
- negation + sentiment phrases (e.g., not okay, never again, can't stand)
- interjections and discourse markers (ugh, wow, omg, wtf)
- intensifiers and emphasis (so, really, extremely, absolutely) especially when attached to emotion or evaluation
- profanity/insults (if present)
- common idioms that match the meaning ONLY when strongly implied by the text
- synonym expansion: add emotion-specific synonyms for extracted items (e.g., "angry" → "furious, irritated, enraged"; "sad" → "heartbroken, down, miserable") as long as they fit the context

Exclusions:
- Remove stopwords unless they are part of a selected phrase (e.g., "not okay" is allowed).
- Exclude purely factual nouns/entities unless they carry emotional meaning (e.g., "betrayal" yes; "chair" no).
- Deduplicate exact duplicates, but keep close variants if useful (e.g., "not okay" and "not ok").

Output ordering:
- Sort outputs by strength/relevance to "{emotion}" (strongest first).

Sentences:
{text}

Relevant Words:
"""
    
    async with semaphore:
        try:
            response = await client.responses.create(
                model=model,
                input=prompt,
                reasoning={"effort": "none"},
                text={"verbosity": "low"},
                max_output_tokens=150  # Increased from 100 to allow more keywords
            )
            keywords = response.output_text.strip()
            return keywords
        except Exception as e:
            print(f"Error extracting keywords: {e}")
            return ""
async def get_embedding_async(client: AsyncOpenAI, text: str, model: str = "text-embedding-3-large", semaphore: asyncio.Semaphore = None) -> np.ndarray:
    """Get single embedding for combined keyword string (async)."""
    async with semaphore:
        try:
            response = await client.embeddings.create(model=model, input=text)
            return np.array(response.data[0].embedding)
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return None

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

def find_top_emotion_match(embedding: np.ndarray, goemotions_embeddings: Dict[str, np.ndarray]) -> Tuple[str, float, Dict]:
    """Find the top matching emotion from GoEmotions embeddings."""
    scores = {}
    for emotion, go_embedding in goemotions_embeddings.items():
        similarity = cosine_similarity(embedding, go_embedding)
        scores[emotion] = similarity
    
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_emotion, top_score = sorted_scores[0]
    
    return top_emotion, top_score, scores

async def process_dataset_async(csv_file: str, client: AsyncOpenAI, goemotions_embeddings: Dict[str, np.ndarray], 
                               max_rows: int = None, max_concurrent_requests: int = 50) -> Dict:
    """Process the dataset with parallel API calls."""
    print(f"Loading dataset from {csv_file}...")
    df = pd.read_csv(csv_file)
    
    if max_rows:
        df = df.head(max_rows)
        print(f"Processing first {max_rows} rows...")
    else:
        print(f"Processing all {len(df)} rows...")
    
    # Semaphore to limit concurrent requests
    semaphore = asyncio.Semaphore(max_concurrent_requests)
    
    # PHASE 1: Extract all keywords in parallel
    print("\n" + "="*80)
    print(f"PHASE 1: Extracting keywords (parallel, max {max_concurrent_requests} concurrent)")
    print("="*80)
    
    async def extract_with_metadata(row_id, response_text, actual_emotion):
        keywords = await extract_emotion_keywords_async(client, response_text, actual_emotion, semaphore=semaphore)
        return {
            'row_id': row_id,
            'response_text': response_text,
            'actual_emotion': actual_emotion,
            'keywords': keywords
        }
    
    tasks = [
        extract_with_metadata(row['ID'], row['Model_Response'], row['Emotion'])
        for _, row in df.iterrows()
    ]
    
    keyword_data = await tqdm_async.gather(*tasks, desc="Extracting keywords")
    
    # PHASE 2: Get embeddings for combined keyword strings in parallel
    print("\n" + "="*80)
    print(f"PHASE 2: Getting embeddings for keyword strings (parallel)")
    print("="*80)
    
    async def embed_with_metadata(data):
        if not data['keywords']:
            return None
        
        # Get embedding for COMBINED keyword string
        embedding = await get_embedding_async(client, data['keywords'], semaphore=semaphore)
        
        if embedding is None:
            return None
        
        return {
            'row_id': data['row_id'],
            'response_text': data['response_text'],
            'actual_emotion': data['actual_emotion'],
            'keywords': data['keywords'],
            'embedding': embedding
        }
    
    tasks = [embed_with_metadata(data) for data in keyword_data]
    embedded_data = await tqdm_async.gather(*tasks, desc="Embedding keywords")
    
    # Filter out None results
    embedded_data = [d for d in embedded_data if d is not None]
    
    # PHASE 3: Compare with GoEmotions embeddings
    print("\n" + "="*80)
    print("PHASE 3: Computing similarities and evaluating")
    print("="*80)
    
    results = []
    hits = 0
    total = 0
    
    for data in tqdm_sync(embedded_data, desc="Evaluating"):
        # Compare with GoEmotions embeddings
        predicted_emotion, top_score, all_scores = find_top_emotion_match(
            data['embedding'], 
            goemotions_embeddings
        )
        
        # Check if it's a hit
        is_hit = (predicted_emotion == data['actual_emotion'])
        if is_hit:
            hits += 1
        total += 1
        
        # Store result
        keyword_list = [k.strip() for k in data['keywords'].split(',')]
        results.append({
            'row_id': data['row_id'],
            'response_text': data['response_text'],
            'extracted_keywords': data['keywords'],
            'keyword_count': len(keyword_list),
            'actual_emotion': data['actual_emotion'],
            'predicted_emotion': predicted_emotion,
            'top_score': float(top_score),
            'is_hit': is_hit,
            'all_scores': {k: float(v) for k, v in sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:10]}
        })
    
    accuracy = (hits / total * 100) if total > 0 else 0
    
    return {
        'summary': {
            'total': total,
            'hits': hits,
            'misses': total - hits,
            'accuracy': accuracy,
            'method': 'emotion_aware_combined_keyword_string_embeddings',
            'max_concurrent_requests': max_concurrent_requests
        },
        'results': results
    }

def print_summary(eval_results: Dict):
    """Print evaluation summary."""
    summary = eval_results['summary']
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS - EMOTION-AWARE KEYWORD EXTRACTION")
    print("="*80)
    print(f"Method: {summary.get('method', 'emotion_aware')}")
    print(f"Max concurrent requests: {summary.get('max_concurrent_requests', 'N/A')}")
    print(f"Total Samples: {summary['total']}")
    print(f"Hits: {summary['hits']}")
    print(f"Misses: {summary['misses']}")
    print(f"Accuracy: {summary['accuracy']:.2f}%")
    print("="*80)
    
    results = eval_results['results']
    
    print("\n" + "="*80)
    print("SAMPLE HITS (First 5)")
    print("="*80)
    hits = [r for r in results if r['is_hit']][:5]
    for i, result in enumerate(hits, 1):
        print(f"\n{i}. Response: {result['response_text'][:100]}...")
        print(f"   Keywords ({result['keyword_count']}): {result['extracted_keywords']}")
        print(f"   Actual: {result['actual_emotion']}")
        print(f"   Predicted: {result['predicted_emotion']} (score: {result['top_score']:.4f})")
    
    print("\n" + "="*80)
    print("SAMPLE MISSES (First 5)")
    print("="*80)
    misses = [r for r in results if not r['is_hit']][:5]
    for i, result in enumerate(misses, 1):
        print(f"\n{i}. Response: {result['response_text'][:100]}...")
        print(f"   Keywords ({result['keyword_count']}): {result['extracted_keywords']}")
        print(f"   Actual: {result['actual_emotion']}")
        print(f"   Predicted: {result['predicted_emotion']} (score: {result['top_score']:.4f})")

def save_results(eval_results: Dict, output_file: str = r'emotion_aware\New_gpt52_emotion_aware_evaluation.json'):
    """Save evaluation results to JSON file."""
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(eval_results, f, indent=2)
    
    print(f"\n\nResults saved to: {output_file}")

async def main_async():
    """Main execution function with async support."""
    start_time = time.time()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    client = AsyncOpenAI(api_key=api_key)
    
    # Load GoEmotions embeddings (combined string method)
    print("Loading GoEmotions embeddings (combined string method)...")
    goemotions_embeddings = load_goemotions_embeddings()
    print(f"Loaded {len(goemotions_embeddings)} GoEmotions emotion embeddings\n")
    
    csv_file = 'synthetic_dataset_10k_with_responses.csv'
    max_rows = None  # Change to None for full dataset
    max_concurrent = 50  # Adjust based on your rate limits
    
    eval_results = await process_dataset_async(
        csv_file, 
        client, 
        goemotions_embeddings, 
        max_rows=max_rows,
        max_concurrent_requests=max_concurrent
    )
    
    print_summary(eval_results)
    save_results(eval_results)
    
    elapsed_time = time.time() - start_time
    print(f"\n✓ Evaluation complete using EMOTION-AWARE keyword extraction!")
    print(f"⏱️  Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.1f} seconds)")

def main():
    """Entry point that runs the async main function."""
    asyncio.run(main_async())

if __name__ == "__main__":
    main()