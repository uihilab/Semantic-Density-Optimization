"""Reproduce the density-ablation statistics reported in the paper from the stored result files.

No API calls. Usage (from the repository root):
    python code/5_analysis/paper_statistics.py

Reports, for the sparse / intermediate / dense runs on the same 9,996 generations:
agreement, macro-P/R/F1, mean SIT count, label-word rate, median margin (Table 4 and Section 5),
and the repetition statistics of the synthetic set (distinct texts, per-(text, target) agreement).
"""
import collections
import json
import os
import re
import statistics
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
R = os.path.join(ROOT, 'results')
sys.stdout.reconfigure(encoding='utf-8')

RUNS = {
    'sparse': 'synthetic_sparse_51.30/New_gpt52_emotion_aware_evaluation.json',
    'intermediate': 'synthetic_intermediate_59.55/New_gpt52_emotion_aware_evaluation.json',
    'dense': 'synthetic_dense_71.61/New_gpt52_emotion_aware_evaluation.json',
}

# Word stems of each label, used to detect the target's own label word.
STEMS = {
    'admiration': ['admir'], 'amusement': ['amus'], 'anger': ['anger', 'angr'], 'annoyance': ['annoy'],
    'approval': ['approv'], 'caring': ['caring'], 'confusion': ['confus'], 'curiosity': ['curio'],
    'desire': ['desir'], 'disappointment': ['disappoint'], 'disapproval': ['disapprov'], 'disgust': ['disgust'],
    'embarrassment': ['embarrass'], 'excitement': ['excit'], 'fear': ['fear'], 'gratitude': ['gratitude', 'grateful'],
    'grief': ['grief', 'griev'], 'joy': ['joy'], 'love': ['love'], 'nervousness': ['nervous'],
    'optimism': ['optimis'], 'pride': ['pride', 'proud'], 'realization': ['realiz', 'realis'], 'relief': ['relie'],
    'remorse': ['remorse'], 'sadness': ['sad'], 'surprise': ['surpris'], 'neutral': ['neutral'],
}


def load(rel):
    with open(os.path.join(R, rel), encoding='utf-8') as f:
        return json.load(f)['results']


def macro(rows):
    labs = sorted(set(r['actual_emotion'] for r in rows))
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        if r['actual_emotion'] == r['predicted_emotion']:
            tp[r['actual_emotion']] += 1
        else:
            fp[r['predicted_emotion']] += 1
            fn[r['actual_emotion']] += 1
    P = Rc = F = 0
    for l in labs:
        p = tp[l] / (tp[l] + fp[l]) if tp[l] + fp[l] else 0
        q = tp[l] / (tp[l] + fn[l]) if tp[l] + fn[l] else 0
        P += p; Rc += q; F += 2 * p * q / (p + q) if p + q else 0
    n = len(labs)
    return P / n, Rc / n, F / n


def label_word_added(r):
    """The target's label word appears in the SITs but not in the input text."""
    sit, txt = r['extracted_keywords'].lower(), r['response_text'].lower()
    return any(re.search(r'\b' + s, sit) and not re.search(r'\b' + s, txt) for s in STEMS[r['actual_emotion']])


def margin(r):
    """cos(target prototype) - cos(best other prototype). Files store the top-10 scores per row;
    when the target is outside the top 10 the returned value is an upper bound (it does not move the median)."""
    sc = r['all_scores']
    g = r['actual_emotion']
    if g in sc:
        return sc[g] - max(v for k, v in sc.items() if k != g)
    return min(sc.values()) - max(sc.values())


D = {k: load(v) for k, v in RUNS.items()}
assert all(a['response_text'] == b['response_text'] and a['actual_emotion'] == b['actual_emotion']
           for k in ('sparse', 'intermediate') for a, b in zip(D[k], D['dense'])), 'runs are not row-aligned'

print('## Density ablation (same 9,996 rows, same prototypes)\n')
print('| Setting | Mean SITs | Hits | Agreement | Macro-P | Macro-R | Macro-F1 | Label word added | Median margin |')
print('|---|---|---|---|---|---|---|---|---|')
for k, rows in D.items():
    n = len(rows)
    h = sum(r['is_hit'] for r in rows)
    mp, mr, mf = macro(rows)
    print('| %s | %.1f | %s/%s | %.2f%% | %.3f | %.3f | %.3f | %.1f%% | %+.4f |' % (
        k, statistics.mean(r['keyword_count'] for r in rows), f'{h:,}', f'{n:,}', 100 * h / n, mp, mr, mf,
        100 * sum(label_word_added(r) for r in rows) / n, statistics.median(margin(r) for r in rows)))

print('\n## Repetition in the synthetic set\n')
bytext = collections.defaultdict(set)
for r in D['dense']:
    bytext[r['response_text']].add(r['actual_emotion'])
multi = sum(1 for s in bytext.values() if len(s) > 1)
print('%s rows, %s distinct texts, %d texts generated for two or more targets.\n' % (
    f"{len(D['dense']):,}", f'{len(bytext):,}', multi))
for k in RUNS:
    first = {}
    for r in D[k]:
        first.setdefault((r['response_text'], r['actual_emotion']), r['is_hit'])
    h = sum(first.values())
    print('- %s: %.2f%% agreement counting each (text, target) pair once (%s/%s)' % (
        k, 100 * h / len(first), f'{h:,}', f'{len(first):,}'))
