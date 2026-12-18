# Semantic Density Optimization for Fine-Grained Emotion Verification

Code, generated data, prototypes and results for the paper *Semantic Density Optimization for Fine-Grained Emotion Verification* (under review).

The verifier takes a text and an intended emotion. GPT-5.2 extracts sentiment indicating terms (SITs), text-embedding-3-large encodes the comma-separated SIT string, and the text is accepted if the intended emotion's prototype ranks first by cosine similarity among 28 GoEmotions prototypes.

## Layout

```
data/          processed GoEmotions files, held-out split, 9,996 synthetic generations
code/          scripts in pipeline order (1_preprocessing ... 5_analysis)
prompts/       the four SIT extraction prompts (sparse, intermediate, dense, count-constrained dense)
prototypes/    the three reference (prototype) sets: full corpus, held-out, synthetic
results/       one folder per reported run; each file stores every scored item
```

## Paper results and where they come from

| Result in the paper | Prototypes | Evaluation | Result file |
|---|---|---|---|
| Single-label corpus, 73.99% (Table 2, Appendix B) | `prototypes/full_corpus` | `code/4_evaluation/full_corpus/compare_embed.py` | `results/full_corpus_73.99/` |
| Held-out 18-emotion split, 75.51% (Table 3) | `prototypes/heldout` | `code/4_evaluation/heldout/compare_fixed.py` | `results/heldout_75.51/` |
| Held-out, label-blind GPT-5.2, 32.71% (Table 3) | none | `code/4_evaluation/heldout/evaluate_gpt52.py` | `results/heldout_gpt52_label_blind_32.71/` |
| Synthetic, sparse SITs, 51.30% (Table 4) | `prototypes/synthetic` | `compare.py` with `prompts/sparse.txt` | `results/synthetic_sparse_51.30/` |
| Synthetic, intermediate SITs, 59.55% (Table 4) | `prototypes/synthetic` | `compare.py` with `prompts/intermediate.txt` | `results/synthetic_intermediate_59.55/` |
| Synthetic, dense SITs, 71.61% (Tables 4-6, Appendix C) | `prototypes/synthetic` | `code/4_evaluation/synthetic/compare.py` | `results/synthetic_dense_71.61/` |
| Synthetic, label-blind RoBERTa, 50.88% (Table 5, Appendix D) | none | `code/4_evaluation/roberta/robert_eval.py` | `results/roberta_50.88/` |
| Sparse example in Table A1 (earlier sparse run) | `prototypes/synthetic` | `compare.py` with `prompts/sparse.txt` | `results/synthetic_sparse_initial_47.98/` |
| Ablation statistics: macro-F1, label-word rate, median margin, repeated generations | none | `code/5_analysis/paper_statistics.py` | printed |

`compare.py` ships with the dense prompt. The sparse and intermediate runs used the same script with the extraction prompt and `max_output_tokens` replaced by the settings in `prompts/` (sparse: 100 tokens, no intended label; intermediate: 150 tokens).

The ablation statistics need no API calls:

```
python code/5_analysis/paper_statistics.py
```

## Pipeline

1. **Preprocessing** (`code/1_preprocessing/`)
   - `cleandata.py`: keeps rows of the raw `goemotions_1.csv` with at most one emotion flag and `example_very_unclear = False` (56,984 rows).
   - `getresp.py`: groups those rows by emotion, giving `data/emotions_with_sentences.json`.
   - `cleanreddit.py`: cleans the text, drops short and Reddit-specific rows and writes ChatML records, giving `data/goemotions_clean_instruct.jsonl` (54,526 rows).
   - `split_dataset.py`: removes the user turn, giving `data/goemotions_clean_instruct_no_questions.jsonl`.
   - The held-out split (`data/goemotions_train.jsonl`, 18,000 rows; `data/goemotions_test.jsonl`, 1,278 rows) is provided as files.
2. **Fine-tuning and generation** (`code/2_finetuning/`)
   - `finetune_config.yaml`: Axolotl config for full fine-tuning of Qwen3-8B on `goemotions_clean_instruct.jsonl`.
   - `test_finetune.py`: the commented block is the generation loop that produced `data/synthetic_dataset_10k_with_responses.csv`. The persona columns it reads are included in that file. Model weights are not released.
3. **Prototypes** (`code/3_prototypes/`). Each class prototype is the embedding of one keyword list extracted from all comments with that label.
   - `full_corpus/`: dense prompt, 200 output tokens, over the 54,526-comment corpus. Neutral is subsampled to 3,500 comments by `neutral.py`.
   - `heldout/`: dense prompt, 200 output tokens, over the 18,000 training comments only.
   - `synthetic/`: intermediate prompt with no output limit, over the 56,984 comments in `data/emotions_with_sentences.json` (before text cleaning). `keyword_GE.py` writes the keyword lists and `goemo_emd.py` embeds them.
4. **Evaluation** (`code/4_evaluation/`): see the table above.
5. **Analysis** (`code/5_analysis/`): `scores.py` writes per-emotion metrics, and `paper_statistics.py` reproduces the ablation statistics.

## Result files

Each evaluation JSON has a `summary` block and a `results` list. A row holds the text, the intended emotion, the extracted SIT string, the SIT count, the predicted emotion, whether it is a hit, and the top cosine scores.

## Running the scripts

```
pip install -r requirements.txt
export OPENAI_API_KEY=...        # PowerShell: $env:OPENAI_API_KEY = "..."
```

- The scripts are the versions that produced the results. File paths near the top of each script refer to the original working directories, so adjust them to this layout before re-running.
- Models: `gpt-5.2` through the OpenAI Responses API (`reasoning.effort = none`, `text.verbosity = low`), `text-embedding-3-large` (3,072 dimensions), Qwen3-8B, and `SamLowe/roberta-base-go_emotions`.
- Hosted model outputs are not fully deterministic. Re-running gives close but not identical numbers; use the stored results to check the reported figures.

## Data source

GoEmotions (Demszky et al., 2020). The raw file `goemotions_1.csv` can be downloaded from the [GoEmotions repository](https://github.com/google-research/google-research/tree/master/goemotions). All files in `data/` are derived from it or generated by the fine-tuned model.
