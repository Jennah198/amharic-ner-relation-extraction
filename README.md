# Morphology-Aware Amharic NER & Relation Extraction

End-to-end NLP pipeline that extracts **persons, organizations, locations and
dates** and **political relations** (who leads what, who met whom, who signed
with whom, …) from Amharic news. It is designed around two properties of
Amharic: Fidel **homophone spelling variation** and **clitics glued onto names**
(`በአዲስ አበባ`, `የኢትዮጵያ`, `ኢትዮጵያን`).

```
scrape / download ─► normalize & clean ─► tokenizers ─► MLM adaptation ─► NER fine-tuning (full / LoRA, + morph. augmentation)
                                                                          │
            web site + FastAPI ◄─ spaCy pipeline (normalizer · morphology · NER · relations) ◄─ evaluation & error analysis
                          │
                       Gradio UI (Hugging Face Space)
```

📄 **[PROCESS.md](PROCESS.md)** documents every step in detail, with commands, design decisions and results.
📊 **[reports/RESULTS.md](reports/RESULTS.md)** collects all metrics. Error analyses are in `reports/eval/`.
📘 **[docs/Project_Report.pdf](docs/Project_Report.pdf)** is a complete step-by-step report with definitions of every concept.

## Results at a glance

| | |
|---|---|
| Corpus | 235,557 normalized sentences (4.0 M tokens): 581 scraped BBC Amharic articles + 9,311 Hub news articles |
| Normalization | 7.9% of MasakhaNER tokens change spelling under homophone folding |
| Tokenizers | Amharic SentencePiece backbone: 1.34 pieces/word vs 2.07 for XLM-R; 57 normalized words added to its vocabulary |
| MLM adaptation | held-out perplexity **12.40 → 9.85** |
| **NER (MasakhaNER amh test)** | **F1 0.760** [95% CI 0.72–0.80], P 0.733, R 0.790 (selected model `dapt_full`); **0.752** for the INT8 version that is served |
| Domain adaptation | no significant NER gain: +0.0005 F1 [95% CI −0.021, +0.020] over the unadapted backbone |
| Morphology | recall on prefixed entities 0.767 → 0.795 after adaptation (6 more of 210; not tested for significance). Clitic augmentation lowered test F1, so the served model does not use it |
| LoRA | 2.8% of weights trainable, val F1 0.787 (≈ full FT), test F1 0.730 |
| Relations | F1 **0.745** end-to-end, 0.973 with gold entities. Both are development scores: we wrote the rules and the 25 test sentences ourselves |
| Serving | INT8: 9.1 ms/sentence, 2.35× faster, 1.8× smaller, −0.009 F1 |

![Web site](docs/site.png)

## Quick start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
uv pip install -r requirements.txt -c requirements.lock && uv pip install -e .
pytest -q

bash scripts/run_pipeline.sh          # full reproduction (~2–3 h on CPU)
```

Serve the trained model (one command, for demos and presentations):

```bash
bash scripts/launch_demo.sh --tb        # web site + API :8000, Gradio :7860, TensorBoard :6006
python scripts/rehearse_demo.py         # checks every endpoint and UI tab -> 8/8 PASS
```

or start the parts by hand:

```bash
uvicorn api.main:app --port 8000                                   # web site at /, API docs at /docs
AMNER_API_URL=http://127.0.0.1:8000 python app/gradio_app.py       # Gradio UI at :7860
tensorboard --logdir runs                                          # training curves at :6006
```

The web site (`web/`, plain HTML/CSS/JS, no build step) marks names in the text as you typed it,
lists relations under the sentence they came from, lets you correct a type and exports CSV or JSON,
in Amharic or English. The API allows 10,000 characters per text and 120 requests per minute and
address (`AMNER_RATE_LIMIT`).

Or run it in a container: `docker build -t amner . && docker run --rm -p 8000:8000 amner`

The Gradio UI has five tabs: **Entities**, **Relations**, **Morphology**, and two "inside the
pipeline" tabs: **Normalization** (raw vs cleaned text with every re-spelled character
highlighted) and **Tokenizer** (splits from five tokenizers next to the clitic analysis).

| Normalization tab | Tokenizer tab |
|---|---|
| ![](docs/ui_normalization.png) | ![](docs/ui_tokenizer.png) |

Training curves of all runs are in TensorBoard (`runs/`, committed):

![TensorBoard](docs/tensorboard.png)

```bash
curl -s localhost:8000/analyze -H 'content-type: application/json' \
  -d '{"text":"የኢትዮጵያ ጠቅላይ ሚኒስትር ዐቢይ አሕመድ ከኬንያው ፕሬዚዳንት ዊልያም ሩቶ ጋር በናይሮቢ ተወያዩ።"}'
```

Use it as a spaCy pipeline:

```python
from amner.spacy_pipeline import build_pipeline
nlp = build_pipeline("artifacts/ner/best")
doc = nlp("ኢትዮጵያ እና ሱዳን በድንበር ጉዳይ ላይ ስምምነት ተፈራረሙ።")
[(e.text, e.label_, e._.lemma_am) for e in doc.ents], doc._.relations
```

Deploy to Hugging Face Spaces (needs `huggingface-cli login` with a write token):

```bash
python scripts/deploy_space.py
```

## Pipeline stages

| # | Stage | Code | Main techniques |
|---|---|---|---|
| 1 | Data collection | `amner.collect.*` | BeautifulSoup scraper (BBC News Amharic, robots-aware), MasakhaNER + news corpora from the HF Hub, Telethon scraper (optional) |
| 2 | Normalization & cleaning | `amner.normalize`, `amner.build_corpus` | ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ homophone folding, labial and digit folding, noise stripping, code-switching policy, de-duplication, test-leakage guard |
| 3 | Tokenization | `amner.tokenization` | BPE and WordPiece (HF `tokenizers`), fertility and clitic-boundary evaluation, backbone vocabulary extension |
| 4 | Adaptation | `amner.train_mlm`, `amner.train_ner` | domain-adaptive MLM, full fine-tuning vs **LoRA (PEFT)**, **morphology-aware augmentation**, BIO tagging |
| 5 | Evaluation | `amner.evaluate`, `amner.evaluate_re` | seqeval F1 (default + strict), per type, normalization ablation, perplexity, **morphological error buckets** |
| 6 | Relations | `amner.relations` | SOV/clitic-aware patterns: LEADER_OF, MET_WITH, AGREEMENT_WITH, CONFLICT_WITH, LOCATED_IN, EVENT_DATE … |
| 7 | Deployment | `amner.spacy_pipeline`, `api/`, `app/` | spaCy custom pipeline, FastAPI, Gradio, INT8 quantization, HF Spaces script |

## Backbone

The brief names `EthioNLP/AmBERTa`, which is not publicly available on the Hub.
We use the public Amharic-only RoBERTa **`rasyosef/roberta-medium-amharic`**.
Any Hub encoder can be swapped in with `--model` / `--base-model`.

## Data & licences

The code is under the [MIT License](LICENSE). MIT does not cover the third-party
material below, news text quoted from it, or the trained weights.

| Source | Licence stated by its authors |
|---|---|
| MasakhaNER | CC BY-NC 4.0 in its dataset card and GitHub README (the Hub tag says "unknown") |
| MasakhaNEWS | Conflicting: Hub tag AFL-3.0, card text non-commercial. We treat it as non-commercial |
| `rasyosef/amharic-news-category-classification` | CC BY 4.0 |
| `rasyosef/roberta-medium-amharic` (base model) | None stated |
| BBC Amharic articles | Copyright BBC |

The trained weights are not published. They derive from non-commercial data and
from a base model with no stated licence, so its author must be asked first.

MasakhaNER, MasakhaNEWS and
`rasyosef/amharic-news-category-classification` are downloaded from the Hub at
run time and not redistributed. BBC articles were scraped politely for
research and are not redistributed either. Only a 200-sentence sample of the
cleaned corpus (without BBC text) and the word-frequency lexicon are committed.
The web font is Noto Sans Ethiopic (SIL Open Font License, `web/fonts/OFL.txt`).
