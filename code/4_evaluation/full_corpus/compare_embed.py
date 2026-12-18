import json
import numpy as np
from openai import AsyncOpenAI
import os
from typing import Dict, Tuple
from tqdm import tqdm as tqdm_sync
from tqdm.asyncio import tqdm as tqdm_async
import asyncio
import time

def load_emotion_embeddings(filepath: str = 'gpt_final/full_emotion_embeddings.json') -> Dict[str, np.ndarray]:
    """Load the 28 emotion embeddings."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    embeddings = {}
    for emotion, content in data.items():
        embeddings[emotion] = np.array(content['embedding'])
    
    print(f"Loaded {len(embeddings)} emotion embeddings: {sorted(embeddings.keys())}")
    return embeddings

def load_test_data(filepath: str = 'gpt_final/goemotions_clean_instruct_no_questions.jsonl') -> list:
    """Load test samples from JSONL."""
    samples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            system_content = item['messages'][0]['content']
            emotion = system_content.split('emotion: ')[1].rstrip('.')
            response = next(m["content"] for m in item["messages"] if m["role"] == "assistant")
            samples.append({
                'id': idx,
                'actual_emotion': emotion,
                'response_text': response
            })
    return samples

async def extract_emotion_keywords_async(client: AsyncOpenAI, text: str, emotion: str, model: str = "gpt-5.2", semaphore: asyncio.Semaphore = None) -> str:
    """Use GPT-5.2 to extract emotion-related keywords (emotion-AWARE)."""
    prompt = f"""You are an expert emotion lexicon extractor.

Task: Given sentences labeled with the emotion "{emotion}", extract a HIGH-RECALL set of terms (single words + short multi-word phrases) that convey, evoke, or strongly correlate with "{emotion}", AND expand them with emotion-specific synonyms.

IMPORTANT: You MUST extract between 20 and 30 keywords/phrases. If the text is short, expand with relevant synonyms to reach at least 20 items.

You MUST do TWO things:
1) Extract emotion-bearing words/phrases grounded in the sentences.
2) For each extracted item, add closely related synonyms/near-synonyms that fit "{emotion}" (even if those synonyms do not appear in the text), while staying faithful to the sentence meaning.

You MAY:
- Use synonyms or near-synonyms that are not literally present in the sentences, but only if they are clearly supported by the sentence meaning and match "{emotion}".
- Produce short multi-word phrases (2–4 words) such as "not good", "fed up with", "so proud", "can't believe it".
- Normalize casing to lowercase.

You MUST:
- Return ONLY a comma-separated list (no quotes, no bullets, no explanations).
- Return between 20 and 30 items.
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

Relevant Words (20-30 items):
"""
    
    async with semaphore:
        try:
            response = await client.responses.create(
                model=model,
                input=prompt,
                reasoning={"effort": "none"},
                text={"verbosity": "low"},
                max_output_tokens=250  # Increased to allow 20-30 keywords
            )
            return response.output_text.strip()
        except Exception as e:
            print(f"Error extracting keywords: {e}")
            return ""

async def get_embedding_async(client: AsyncOpenAI, text: str, model: str = "text-embedding-3-large", semaphore: asyncio.Semaphore = None) -> np.ndarray:
    """Get embedding for text."""
    async with semaphore:
        try:
            response = await client.embeddings.create(model=model, input=text)
            return np.array(response.data[0].embedding)
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return None

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity."""
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def find_top_emotion_match(embedding: np.ndarray, emotion_embeddings: Dict[str, np.ndarray]) -> Tuple[str, float, Dict]:
    """Find the top matching emotion."""
    scores = {emotion: cosine_similarity(embedding, emb) for emotion, emb in emotion_embeddings.items()}
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_emotion, top_score = sorted_scores[0]
    return top_emotion, top_score, scores

async def process_dataset_async(samples: list, client: AsyncOpenAI, emotion_embeddings: Dict[str, np.ndarray], 
                                max_samples: int = None, max_concurrent: int = 50) -> Dict:
    """Process dataset with parallel API calls."""
    
    if max_samples:
        samples = samples[:max_samples]
        print(f"Processing first {max_samples} samples...")
    else:
        print(f"Processing all {len(samples)} samples...")
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    # PHASE 1: Extract keywords
    print("\n" + "="*80)
    print(f"PHASE 1: Extracting keywords (max {max_concurrent} concurrent)")
    print("="*80)
    
    async def extract_with_metadata(sample):
        keywords = await extract_emotion_keywords_async(client, sample['response_text'], sample['actual_emotion'], semaphore=semaphore)
        return {**sample, 'keywords': keywords}
    
    tasks = [extract_with_metadata(s) for s in samples]
    keyword_data = await tqdm_async.gather(*tasks, desc="Extracting keywords")
    
    # PHASE 2: Get embeddings
    print("\n" + "="*80)
    print("PHASE 2: Getting embeddings")
    print("="*80)
    
    async def embed_with_metadata(data):
        if not data['keywords']:
            return None
        embedding = await get_embedding_async(client, data['keywords'], semaphore=semaphore)
        if embedding is None:
            return None
        return {**data, 'embedding': embedding}
    
    tasks = [embed_with_metadata(d) for d in keyword_data]
    embedded_data = await tqdm_async.gather(*tasks, desc="Embedding keywords")
    embedded_data = [d for d in embedded_data if d is not None]
    
    # PHASE 3: Evaluate
    print("\n" + "="*80)
    print("PHASE 3: Evaluating against 28 emotion embeddings")
    print("="*80)
    
    results = []
    hits = 0
    keyword_counts = []
    per_emotion_stats = {e: {'total': 0, 'hits': 0} for e in emotion_embeddings.keys()}
    
    for data in tqdm_sync(embedded_data, desc="Evaluating"):
        predicted_emotion, top_score, all_scores = find_top_emotion_match(data['embedding'], emotion_embeddings)
        
        actual = data['actual_emotion']
        is_hit = (predicted_emotion == actual)
        
        if is_hit:
            hits += 1
        
        per_emotion_stats[actual]['total'] += 1
        if is_hit:
            per_emotion_stats[actual]['hits'] += 1
        
        keyword_list = [k.strip() for k in data['keywords'].split(',') if k.strip()]
        keyword_counts.append(len(keyword_list))
        
        results.append({
            'id': data['id'],
            'response_text': data['response_text'],
            'extracted_keywords': data['keywords'],
            'keyword_count': len(keyword_list),
            'actual_emotion': actual,
            'predicted_emotion': predicted_emotion,
            'top_score': float(top_score),
            'is_hit': is_hit,
            'top_5_scores': {k: float(v) for k, v in sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:5]}
        })
    
    total = len(results)
    accuracy = (hits / total * 100) if total > 0 else 0
    
    # Per-emotion accuracy
    per_emotion_accuracy = {}
    for emotion, stats in per_emotion_stats.items():
        if stats['total'] > 0:
            per_emotion_accuracy[emotion] = {
                'total': stats['total'],
                'hits': stats['hits'],
                'accuracy': stats['hits'] / stats['total'] * 100
            }
    
    return {
        'summary': {
            'total': total,
            'hits': hits,
            'misses': total - hits,
            'accuracy': accuracy,
            'avg_keywords': np.mean(keyword_counts),
            'min_keywords': min(keyword_counts),
            'max_keywords': max(keyword_counts),
            'method': 'emotion_aware_keyword_extraction_vs_28_embeddings'
        },
        'per_emotion_accuracy': per_emotion_accuracy,
        'results': results
    }

def print_summary(eval_results: Dict):
    """Print evaluation summary."""
    summary = eval_results['summary']
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"Total Samples: {summary['total']}")
    print(f"Hits: {summary['hits']}")
    print(f"Misses: {summary['misses']}")
    print(f"Overall Accuracy: {summary['accuracy']:.2f}%")
    print(f"\nKeyword Stats: avg={summary['avg_keywords']:.1f}, min={summary['min_keywords']}, max={summary['max_keywords']}")
    
    print("\n" + "="*80)
    print("PER-EMOTION ACCURACY")
    print("="*80)
    per_emotion = eval_results['per_emotion_accuracy']
    for emotion in sorted(per_emotion.keys()):
        stats = per_emotion[emotion]
        print(f"  {emotion:15s}: {stats['accuracy']:5.1f}% ({stats['hits']:4d}/{stats['total']:4d})")
    
    print("\n" + "="*80)
    print("SAMPLE HITS (First 3)")
    print("="*80)
    hits = [r for r in eval_results['results'] if r['is_hit']][:3]
    for i, r in enumerate(hits, 1):
        print(f"\n{i}. \"{r['response_text'][:80]}...\"")
        print(f"   Keywords ({r['keyword_count']}): {r['extracted_keywords'][:80]}...")
        print(f"   Actual: {r['actual_emotion']} | Predicted: {r['predicted_emotion']} (score: {r['top_score']:.4f})")
    
    print("\n" + "="*80)
    print("SAMPLE MISSES (First 3)")
    print("="*80)
    misses = [r for r in eval_results['results'] if not r['is_hit']][:3]
    for i, r in enumerate(misses, 1):
        print(f"\n{i}. \"{r['response_text'][:80]}...\"")
        print(f"   Keywords ({r['keyword_count']}): {r['extracted_keywords'][:80]}...")
        print(f"   Actual: {r['actual_emotion']} | Predicted: {r['predicted_emotion']} (score: {r['top_score']:.4f})")

def save_results(eval_results: Dict, output_file: str = 'gpt_final/evaluation_results.json'):
    """Save results to JSON."""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nResults saved to: {output_file}")

async def main_async():
    start_time = time.time()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    client = AsyncOpenAI(api_key=api_key)
    
    # Load emotion embeddings
    print("Loading 28 emotion embeddings...")
    emotion_embeddings = load_emotion_embeddings('gpt_final/full_emotion_embeddings.json')
    
    # Load test data
    print("\nLoading test samples...")
    samples = load_test_data('gpt_final/goemotions_clean_instruct_no_questions.jsonl')
    print(f"Loaded {len(samples)} samples")
    
    # Process
    max_samples = None  # Set to e.g. 500 for quick test
    max_concurrent = 50
    
    eval_results = await process_dataset_async(
        samples, client, emotion_embeddings,
        max_samples=max_samples,
        max_concurrent=max_concurrent
    )
    
    print_summary(eval_results)
    save_results(eval_results)
    
    elapsed = time.time() - start_time
    print(f"\n✓ Evaluation complete!")
    print(f"⏱️ Total time: {elapsed/60:.2f} minutes ({elapsed:.1f} seconds)")

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()