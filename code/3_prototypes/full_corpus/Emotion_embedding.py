import json
import numpy as np
from openai import OpenAI
import os
from typing import Dict
from tqdm import tqdm
import time

def load_train_data(filepath: str = 'gpt_final/goemotions_clean_instruct_no_questions.jsonl') -> Dict[str, list]:
    """Load data and group responses by emotion."""
    emotion_responses = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            # Extract emotion from system message
            system_content = item['messages'][0]['content']
            emotion = system_content.split('emotion: ')[1].rstrip('.')
            
            # Extract assistant response
            response = next(m["content"] for m in item["messages"] if m["role"] == "assistant")
            
            if emotion not in emotion_responses:
                emotion_responses[emotion] = []
            emotion_responses[emotion].append(response)
    
    return emotion_responses

def extract_emotion_keywords(client: OpenAI, sentences: list, emotion: str, model: str = "gpt-5.2") -> str:
    """Use GPT-5.2 to extract emotion-related keywords with synonym expansion."""
    # Use ALL sentences (no limit)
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
        keywords = response.output_text.strip()

        return keywords
    except Exception as e:
        print(f"\n  ⚠ Error extracting keywords for {emotion}: {e}")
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
    print("CREATING EMOTION EMBEDDINGS FROM FULL DATASET (ALL 28 EMOTIONS)")
    print("="*80)
    
    # Load data grouped by emotion from the no-questions file
    print("\nLoading data from goemotions_clean_instruct_no_questions.jsonl...")
    emotion_responses = load_train_data('gpt_final/goemotions_clean_instruct_no_questions.jsonl')
    
    # Process ALL emotions
    all_emotions = sorted(emotion_responses.keys())
    
    total_samples = sum(len(responses) for responses in emotion_responses.values())
    print(f"\nLoaded {len(all_emotions)} emotions with {total_samples} total samples:")
    for emotion in all_emotions:
        print(f"  {emotion:15s}: {len(emotion_responses[emotion]):5d} samples")
    
    emotion_embeddings = {}
    emotion_keywords_data = {}
    
    print("\n" + "="*80)
    print(f"PROCESSING ALL {len(all_emotions)} EMOTIONS")
    print("="*80)
    
    for i, emotion in enumerate(all_emotions, 1):
        print(f"\n[{i}/{len(all_emotions)}] Processing: {emotion}...")
        
        responses = emotion_responses[emotion]
        
        # Extract keywords using emotion-aware prompt
        keywords_str = extract_emotion_keywords(client, responses, emotion)
        
        if not keywords_str:
            print(f"  ⚠ Warning: No keywords extracted for {emotion}")
            continue
        
        # Parse keywords
        keyword_list = [k.strip() for k in keywords_str.split(',') if k.strip()]
        
        print(f"  ✓ Extracted {len(keyword_list)} keywords from {len(responses)} samples")
        print(f"    Preview: {', '.join(keyword_list[:8])}...")
        
        # Get embedding for the COMBINED keyword string
        embedding = get_embedding(client, keywords_str)
        
        if embedding is None:
            print(f"  ⚠ Warning: Failed to get embedding for {emotion}")
            continue
        
        print(f"  ✓ Embedding created (dim: {len(embedding)})")
        
        # Store results
        emotion_embeddings[emotion] = embedding
        emotion_keywords_data[emotion] = {
            'keywords': keyword_list,
            'keywords_string': keywords_str,
            'keyword_count': len(keyword_list),
            'sample_count': len(responses),
            'embedding': embedding.tolist()
        }
        
        # Brief pause to respect rate limits
        time.sleep(0.5)
    
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    # Save embeddings as JSON
    output_dir = 'gpt_final'
    os.makedirs(output_dir, exist_ok=True)
    
    output_json = f'{output_dir}/full_emotion_embeddings.json'
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(emotion_keywords_data, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved to {output_json}")
    
    # Save embeddings as NPZ for efficient loading
    output_npz = f'{output_dir}/full_emotion_embeddings.npz'
    np.savez(output_npz, **{emotion: emb for emotion, emb in emotion_embeddings.items()})
    print(f"✓ Saved to {output_npz}")
    
    # Print summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Total emotions processed: {len(emotion_embeddings)}")
    print(f"Total samples used: {total_samples}")
    print(f"Embedding dimension: {len(list(emotion_embeddings.values())[0])}")
    print("\nKeyword counts per emotion:")
    for emotion in sorted(emotion_keywords_data.keys()):
        data = emotion_keywords_data[emotion]
        print(f"  {emotion:15s}: {data['keyword_count']:3d} keywords from {data['sample_count']:5d} samples")
    
    total_keywords = sum(data['keyword_count'] for data in emotion_keywords_data.values())
    avg_keywords = total_keywords / len(emotion_keywords_data)
    print(f"\nTotal keywords extracted: {total_keywords}")
    print(f"Average keywords per emotion: {avg_keywords:.1f}")
    print("="*80)
    print("✓ All emotion embeddings created successfully!")

if __name__ == "__main__":
    main()