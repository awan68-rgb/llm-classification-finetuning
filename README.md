# LLM Classification Finetuning

Predicting which of two LLM responses a human prefers (Chatbot Arena data), following CRISP-DM.

**Competition:** https://www.kaggle.com/competitions/llm-classification-finetuning

## Approach
1. EDA: balanced classes, long texts, strong length bias
2. Preparation: parse multi-turn text, 90/10 group split by prompt
3. Baseline: TF-IDF + length features + Logistic Regression
4. Model: fine-tuned DeBERTa-v3-base, blended with the baseline

## Results (log loss, lower is better)
| Model | Validation | Leaderboard |
|---|---|---|
| Uniform guess | 1.0986 | - |
| Baseline | 1.0401 | 1.04987 |
| DeBERTa blend | TBD | TBD |

## How to run
Open the notebook on Kaggle, add the competition data and `deberta-v3-base` as inputs, and enable a GPU.
