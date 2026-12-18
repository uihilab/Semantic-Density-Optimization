import os
import json
import time
from openai import OpenAI

# 1. Configuration
# Replace with your actual OpenAI API key
API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize the OpenAI Client
client = OpenAI(api_key=API_KEY)

# GPT-5.2 is the latest flagship model
MODEL_ID = "gpt-5.2"

def get_emotion_keywords(emotion, sentences):
    """
    Sends a prompt to GPT-5.2 to extract relevant keywords using the Responses API.
    """
    sentences_text = "\n".join(sentences)
    
    prompt = f"""You are an expert emotion lexicon extractor.

Task: Given sentences labeled with the emotion "{emotion}", extract a HIGH-RECALL set of terms (single words + short multi-word phrases) that convey, evoke, or strongly correlate with "{emotion}".

You MAY:
- Use synonyms or near-synonyms that are not literally present in the sentences, but only if they are clearly supported by the sentence meaning.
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
- common idioms that match the meaning (e.g., "over the moon" for joy) ONLY when strongly implied by the text

Exclusions:
- Remove stopwords unless they are part of a selected phrase (e.g., "not okay" is allowed).
- Exclude purely factual nouns/entities unless they carry emotional meaning (e.g., "betrayal" yes; "chair" no).
- Deduplicate exact duplicates, but keep close variants if useful (e.g., "not okay" and "not ok").

Output ordering:
- Sort outputs by strength/relevance to "{emotion}" (strongest first).

Sentences:
{sentences_text}

Relevant Words:
"""
    
    try:
        response = client.responses.create(
            model=MODEL_ID,
            input=prompt,
            reasoning={
                "effort": "none"  # Minimal reasoning for faster results
            },
            text={
                "verbosity": "low"  # Concise output
            }
        )
        
        # Extract the text from the response
        return response.output_text.strip()
        
    except Exception as e:
        print(f"Error processing {emotion}: {e}")
        return ""

def main():
    file_path = 'emotions_with_sentences.json'
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    emotion_keywords = {}

    print(f"Starting keyword extraction using {MODEL_ID}...")
    print("="*60)

    for emotion, sentences in data.items():
        print(f"Processing emotion: {emotion}...")
        
        # Use all sentences without limiting
        keywords_str = get_emotion_keywords(emotion, sentences)
        
        if keywords_str:
            # Clean up and parse the comma-separated list
            keyword_list = [w.strip() for w in keywords_str.split(',') if w.strip()]
            emotion_keywords[emotion] = keyword_list
            print(f"  ✓ Extracted {len(keyword_list)} keywords")
        else:
            emotion_keywords[emotion] = []
            print(f"  ✗ No keywords extracted")
        
        # Brief pause to respect rate limits
        time.sleep(0.5)

    # Save results
    output_file = 'new_res/New_emotion_keywords_extracted.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(emotion_keywords, f, indent=4, ensure_ascii=False)

    print("\n" + "="*60)
    print(f"SUCCESS! Extracted keywords saved to {output_file}")
    print("="*60)
    
    # Print summary
    print("\nSUMMARY:")
    print("-"*60)
    total_keywords = 0
    for emotion, keywords in emotion_keywords.items():
        total_keywords += len(keywords)
        preview = ', '.join(keywords[:5])
        if len(keywords) > 5:
            preview += "..."
        print(f"{emotion:15} - {len(keywords):3} keywords: {preview}")
    
    print("-"*60)
    print(f"Total unique keywords across all emotions: {total_keywords}")

if __name__ == "__main__":
    main()