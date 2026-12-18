import os
import json
import time
import asyncio
import random
from typing import Dict, Tuple, List, Optional
from collections import defaultdict, deque

import numpy as np
from openai import AsyncOpenAI
from tqdm import tqdm


# =========================
# CONFIG
# =========================
TRAIN_EMB_JSON = "finalone/train_emotion_embeddings.json"   # your saved prototypes
TEST_JSONL = "goemotions_test.jsonl"
OUT_JSON = "finalone/test_evaluation_results.json"

MODEL_KEYWORDS = "gpt-5.2"
MODEL_EMBED = "text-embedding-3-large"

# Your org says gpt-5.2 RPM limit = 500. Stay under to avoid 429 spikes.
KEYWORD_RPM_LIMIT = 470

# controls how many samples run concurrently; RPM limiter smooths the actual API call rate
MAX_CONCURRENT_TASKS = 50

# your original code used 150 output tokens; keeping that to match behavior.
# increase if you want longer keyword lists.
KEYWORD_MAX_OUTPUT_TOKENS = 150

MAX_SAMPLES: Optional[int] = None  # set e.g. 200 for quick test
BATCH_TASKS = 400                  # schedule in manageable chunks


# =========================
# RATE LIMITER (sliding 60s window)
# =========================
class SlidingWindowRateLimiter:
    def __init__(self, max_calls: int, period_s: float = 60.0):
        self.max_calls = max_calls
        self.period_s = period_s
        self.calls = deque()
        self.lock = asyncio.Lock()

    async def acquire(self):
        while True:
            async with self.lock:
                now = time.monotonic()
                while self.calls and (now - self.calls[0]) >= self.period_s:
                    self.calls.popleft()

                if len(self.calls) < self.max_calls:
                    self.calls.append(now)
                    return

                wait_s = self.period_s - (now - self.calls[0])
                wait_s = max(wait_s, 0.05)

            await asyncio.sleep(wait_s)


# =========================
# IO
# =========================
def load_train_embeddings(filepath: str = TRAIN_EMB_JSON) -> Dict[str, np.ndarray]:
    """Load train emotion embeddings and normalize for fast cosine."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    emb = {}
    for emotion, content in data.items():
        v = np.array(content["embedding"], dtype=np.float32)
        emb[emotion] = v / (np.linalg.norm(v) + 1e-12)
    return emb


def load_test_data(filepath: str = TEST_JSONL) -> List[dict]:
    """Load test samples (system + assistant)."""
    out = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            system_content = item["messages"][0]["content"]
            emotion = system_content.split("emotion: ")[1].rstrip(".")
            assistant_response = next(m["content"] for m in item["messages"] if m["role"] == "assistant")
            out.append({"emotion": emotion, "response": assistant_response})
    return out


# =========================
# MATH
# =========================
def top_match(v_norm: np.ndarray, train_emb_norm: Dict[str, np.ndarray]) -> Tuple[str, float, Dict[str, float]]:
    scores = {emo: float(np.dot(v_norm, proto)) for emo, proto in train_emb_norm.items()}
    top_emo = max(scores.items(), key=lambda x: x[1])[0]
    return top_emo, scores[top_emo], scores


# =========================
# RETRIES
# =========================
async def with_retries(coro_fn, *, max_retries: int = 8, base_delay: float = 0.25):
    """
    Retry transient failures (esp 429) with exponential backoff + jitter.
    """
    for attempt in range(max_retries + 1):
        try:
            return await coro_fn()
        except Exception as e:
            msg = str(e).lower()
            is_429 = ("error code: 429" in msg) or ("rate limit" in msg) or ("rate_limit" in msg)

            if attempt == max_retries:
                raise

            delay = base_delay * (2 ** attempt)
            if is_429:
                delay = max(delay, 0.25)

            delay *= (0.7 + 0.6 * random.random())
            await asyncio.sleep(delay)


# =========================
# YOUR SAME PROMPT (unchanged)
# =========================
def build_emotion_aware_prompt(text: str, emotion: str) -> str:
    return f"""You are an expert emotion lexicon extractor.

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


# =========================
# ASYNC CALLS
# =========================
async def extract_emotion_keywords_async(
    client: AsyncOpenAI,
    text: str,
    emotion: str,
    rpm_limiter: SlidingWindowRateLimiter,
) -> str:
    prompt = build_emotion_aware_prompt(text, emotion)

    async def _call():
        await rpm_limiter.acquire()
        resp = await client.responses.create(
            model=MODEL_KEYWORDS,
            input=prompt,
            reasoning={"effort": "none"},
            text={"verbosity": "low"},
            max_output_tokens=KEYWORD_MAX_OUTPUT_TOKENS,
        )
        return resp.output_text.strip()

    try:
        return await with_retries(_call)
    except Exception as e:
        print(f"\n⚠ keyword extraction error: {e}")
        return ""


async def get_embedding_async(client: AsyncOpenAI, text: str) -> Optional[np.ndarray]:
    async def _call():
        resp = await client.embeddings.create(model=MODEL_EMBED, input=text)
        v = np.array(resp.data[0].embedding, dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    try:
        return await with_retries(_call, max_retries=6, base_delay=0.2)
    except Exception as e:
        print(f"\n⚠ embedding error: {e}")
        return None


async def process_one(
    idx: int,
    sample: dict,
    client: AsyncOpenAI,
    train_emb_norm: Dict[str, np.ndarray],
    rpm_limiter: SlidingWindowRateLimiter,
) -> Optional[dict]:
    actual = sample["emotion"]
    response_text = sample["response"]

    # NOTE: same as your previous pipeline: extraction is emotion-aware (label-conditioned)
    keywords = await extract_emotion_keywords_async(client, response_text, actual, rpm_limiter)
    if not keywords:
        return None

    emb = await get_embedding_async(client, keywords)
    if emb is None:
        return None

    pred, top_score, all_scores = top_match(emb, train_emb_norm)
    is_hit = (pred == actual)

    kw_list = [k.strip() for k in keywords.split(",") if k.strip()]
    top5 = dict(sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:5])

    return {
        "index": idx,
        "response": response_text,
        "extracted_keywords": keywords,
        "keyword_count": len(kw_list),
        "actual_emotion": actual,
        "predicted_emotion": pred,
        "top_score": float(top_score),
        "is_hit": bool(is_hit),
        "top5_scores": {k: float(v) for k, v in top5.items()},
    }


# =========================
# SUMMARY + SAVE
# =========================
def print_summary(results: List[dict], elapsed_s: float):
    total = len(results)
    hits = sum(1 for r in results if r["is_hit"])
    acc = (hits / total * 100) if total else 0.0

    print("\n" + "=" * 80)
    print("TEST SET EVALUATION RESULTS")
    print("=" * 80)
    print(f"Total: {total} | Hits: {hits} | Misses: {total - hits} | Accuracy: {acc:.2f}%")
    print(f"Time: {elapsed_s/60:.2f} min ({elapsed_s:.1f}s)")
    print("=" * 80)

    emotion_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        emo = r["actual_emotion"]
        emotion_stats[emo]["total"] += 1
        emotion_stats[emo]["correct"] += int(r["is_hit"])

    print("\n" + "=" * 80)
    print("PER-EMOTION ACCURACY")
    print("=" * 80)
    for emo in sorted(emotion_stats.keys()):
        c = emotion_stats[emo]["correct"]
        t = emotion_stats[emo]["total"]
        ea = (c / t * 100) if t else 0.0
        print(f"{emo:15s}: {c:4d}/{t:4d} = {ea:6.2f}%")


def save_results(results: List[dict], out_json: str = OUT_JSON):
    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    summary = {
        "total": len(results),
        "hits": sum(1 for r in results if r["is_hit"]),
        "accuracy": (sum(1 for r in results if r["is_hit"]) / len(results) * 100) if results else 0.0,
        "keyword_rpm_limit": KEYWORD_RPM_LIMIT,
        "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
        "keyword_max_output_tokens": KEYWORD_MAX_OUTPUT_TOKENS,
        "model_keywords": MODEL_KEYWORDS,
        "model_embedding": MODEL_EMBED,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Saved JSON: {out_json}")


# =========================
# MAIN
# =========================
async def main_async():
    start = time.time()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    client = AsyncOpenAI(api_key=api_key)

    print("Loading train emotion embeddings...")
    train_emb_norm = load_train_embeddings(TRAIN_EMB_JSON)
    print(f"Loaded {len(train_emb_norm)} emotions: {', '.join(sorted(train_emb_norm.keys()))}\n")

    print("Loading test data...")
    test_samples = load_test_data(TEST_JSONL)
    if MAX_SAMPLES is not None:
        test_samples = test_samples[:MAX_SAMPLES]
    print(f"Loaded {len(test_samples)} test samples\n")

    rpm_limiter = SlidingWindowRateLimiter(KEYWORD_RPM_LIMIT, 60.0)
    task_sem = asyncio.Semaphore(MAX_CONCURRENT_TASKS)

    async def guarded(i, s):
        async with task_sem:
            return await process_one(i, s, client, train_emb_norm, rpm_limiter)

    results: List[dict] = []
    n = len(test_samples)

    print("=" * 80)
    print(f"RUNNING EVAL | concurrency={MAX_CONCURRENT_TASKS} | keyword_rpm={KEYWORD_RPM_LIMIT}")
    print("=" * 80)

    pbar = tqdm(total=n, desc="Evaluating", unit="sample")

    for batch_start in range(0, n, BATCH_TASKS):
        batch = test_samples[batch_start: batch_start + BATCH_TASKS]
        tasks = [asyncio.create_task(guarded(batch_start + i, s)) for i, s in enumerate(batch)]

        for coro in asyncio.as_completed(tasks):
            r = await coro
            if r is not None:
                results.append(r)
            pbar.update(1)

    pbar.close()

    elapsed = time.time() - start
    print_summary(results, elapsed)
    save_results(results, OUT_JSON)


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
