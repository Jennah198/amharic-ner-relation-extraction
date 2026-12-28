---
language: am
library_name: transformers
pipeline_tag: token-classification
base_model: rasyosef/roberta-medium-amharic
datasets: [masakhane/masakhaner]
---
# Amharic NER (PER, ORG, LOC, DATE)

RoBERTa encoder adapted to 26k sentences of Amharic news, then fine-tuned on the Amharic part of MasakhaNER (1,750 training sentences).

**Input must be normalized first** with `amner.normalize.normalize`; the model was trained on homophone-folded spelling.

| MasakhaNER Amharic test set (500 sentences) | F1 |
|---|---:|
| FP32 | 0.760 (95% CI 0.72-0.80) |
| INT8, as served | 0.752 |
| PER / LOC / DATE / ORG (FP32) | 0.84 / 0.81 / 0.70 / 0.58 |

## Limits
- One training seed. The gain over the same model without domain adaptation is not statistically significant.
- Organisations are missed or cut short often. Text other than edited news was not evaluated.
- Scores are raw softmax values, not calibrated probabilities.
- Do not use the output as evidence about a person without checking the source text.

## Licence
Not settled: do not publish these weights yet. The base model, `rasyosef/roberta-medium-amharic`, states no licence, so its author must be asked first. The training data (MasakhaNER) is CC BY-NC 4.0 according to its authors, so the intended licence for the weights is CC BY-NC 4.0, with credit to MasakhaNER, MasakhaNEWS and rasyosef. The project's MIT License covers the code only.
