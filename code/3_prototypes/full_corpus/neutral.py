import json
import numpy as np
from openai import OpenAI
import os
import random

# GPT-5.2 has ~128K context. Safe limit: ~3500 sentences (accounting for prompt overhead)
MAX_SENTENCES = 3500

def load_neutral_data(filepath: str = 'gpt_final/goemotions_clean_instruct_no_questions.jsonl') -> list:
    """Load only neutral emotion responses."""
    neutral_responses = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            system_content = item['messages'][0]['content']
            emotion = system_content.split('emotion: ')[1].rstrip('.')
            
            if emotion == 'neutral':
                response = next(m["content"] for m in item["messages"] if m["role"] == "assistant")
                neutral_responses.append(response)
    
    return neutral_responses

def extract_emotion_keywords(client: OpenAI, sentences: list, emotion: str, model: str = "gpt-5.2") -> str:
    """Use GPT-5.2 to extract emotion-related keywords."""
    text = "\n".join(sentences)
        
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
    
    try:
        response = client.responses.create(
            model=model,
            input=prompt,
            reasoning={"effort": "none"},
            text={"verbosity": "low"},
            max_output_tokens=200
        )
        return response.output_text.strip()
    except Exception as e:
        print(f"  ⚠ Error extracting keywords: {e}")
        return ""

def get_embedding(client: OpenAI, text: str, model: str = "text-embedding-3-large") -> np.ndarray:
    """Get embedding for combined keyword string."""
    try:
        response = client.embeddings.create(model=model, input=text)
        return np.array(response.data[0].embedding)
    except Exception as e:
        print(f"  ⚠ Error getting embedding: {e}")
        return None

def main():
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    client = OpenAI(api_key=api_key)
    
    print("="*80)
    print("PROCESSING NEUTRAL EMOTION ONLY (WITH SENTENCE LIMIT)")
    print("="*80)
    
    # Load neutral responses
    print("\nLoading neutral responses...")
    neutral_responses = load_neutral_data()
    total_neutral = len(neutral_responses)
    print(f"Total neutral samples: {total_neutral}")
    
    # Sample if over limit
    if total_neutral > MAX_SENTENCES:
        print(f"⚠ Exceeds limit! Randomly sampling {MAX_SENTENCES} sentences...")
        random.seed(42)  # Reproducible sampling
        neutral_responses = random.sample(neutral_responses, MAX_SENTENCES)
    
    print(f"Using {len(neutral_responses)} sentences for keyword extraction")
    
    # Extract keywords
    print("\nExtracting keywords for 'neutral'...")
    keywords_str = extract_emotion_keywords(client, neutral_responses, 'neutral')
    
    if not keywords_str:
        print("⚠ Failed to extract keywords!")
        return
    
    keyword_list = [k.strip() for k in keywords_str.split(',') if k.strip()]
    print(f"✓ Extracted {len(keyword_list)} keywords")
    print(f"  Preview: {', '.join(keyword_list[:10])}...")
    
    # Get embedding
    print("\nGenerating embedding...")
    embedding = get_embedding(client, keywords_str)
    
    if embedding is None:
        print("⚠ Failed to get embedding!")
        return
    
    print(f"✓ Embedding created (dim: {len(embedding)})")
    
    # Prepare neutral data
    neutral_data = {
        'keywords': keyword_list,
        'keywords_string': keywords_str,
        'keyword_count': len(keyword_list),
        'sample_count': total_neutral,
        'samples_used': len(neutral_responses),
        'embedding': embedding.tolist()
    }
    
    # Load existing files and merge
    output_dir = 'gpt_final'
    json_path = f'{output_dir}/full_emotion_embeddings.json'
    npz_path = f'{output_dir}/full_emotion_embeddings.npz'
    
    # Merge with JSON
    if os.path.exists(json_path):
        print(f"\nMerging with existing {json_path}...")
        with open(json_path, 'r', encoding='utf-8') as f:
            existing_json = json.load(f)
        existing_json['neutral'] = neutral_data
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(existing_json, f, indent=2, ensure_ascii=False)
        print(f"✓ Updated {json_path} (now has {len(existing_json)} emotions)")
    else:
        print(f"\nCreating new {json_path}...")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({'neutral': neutral_data}, f, indent=2, ensure_ascii=False)
        print(f"✓ Created {json_path}")
    
    # Merge with NPZ
    if os.path.exists(npz_path):
        print(f"\nMerging with existing {npz_path}...")
        existing_npz = dict(np.load(npz_path))
        existing_npz['neutral'] = embedding
        np.savez(npz_path, **existing_npz)
        print(f"✓ Updated {npz_path} (now has {len(existing_npz)} emotions)")
    else:
        print(f"\nCreating new {npz_path}...")
        np.savez(npz_path, neutral=embedding)
        print(f"✓ Created {npz_path}")
    
    print("\n" + "="*80)
    print("NEUTRAL PROCESSING COMPLETE")
    print("="*80)
    print(f"Total neutral samples: {total_neutral}")
    print(f"Samples used: {len(neutral_responses)} (limit: {MAX_SENTENCES})")
    print(f"Keywords extracted: {len(keyword_list)}")
    print(f"Embedding dimension: {len(embedding)}")

if __name__ == "__main__":
    main()