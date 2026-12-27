"""One entry point used by the FastAPI backend, the web UI and the HF Space."""

from __future__ import annotations

import os
import time
from functools import lru_cache

from .morphology import DEFAULT_ANALYZER
from .spacy_pipeline import build_pipeline

DEFAULT_MODEL = os.environ.get("AMNER_MODEL_DIR", "artifacts/ner/best")


@lru_cache(maxsize=2)
def get_pipeline(model_dir: str = DEFAULT_MODEL, quantize: bool = True):
    # int8 dynamic quantization is on by default for serving (see reports/optimization.json)
    return build_pipeline(model_dir, quantize=quantize)


def analyze(text: str, model_dir: str = DEFAULT_MODEL, quantize: bool = True) -> dict:
    nlp = get_pipeline(model_dir, quantize)
    t0 = time.perf_counter()
    doc = nlp(text)
    ms = (time.perf_counter() - t0) * 1000
    raw = doc.user_data["raw_spans"]

    def raw_range(start: int, end: int) -> dict:
        """Offsets into the text as the caller sent it (tokens start..end)."""
        a, b = raw[start][0], raw[end - 1][1]
        return {"raw_start": a, "raw_end": b, "raw_text": text[a:b]}

    def display(start: int, end: int, lemma: str) -> str:
        """The lemma in the caller's own spelling (ዐቢይ, not አቢይ)."""
        a, b = raw[start][0], raw[end - 1][1]
        pre = len(DEFAULT_ANALYZER.strip_prefix(doc[start].text)[0])
        suf = len(DEFAULT_ANALYZER.strip_suffix(doc[end - 1].text)[1])
        if any(raw[i][1] - raw[i][0] != len(doc[i].text) for i in (start, end - 1)):
            return lemma  # re-spelling changed the length: clitic positions differ
        return " ".join(text[a + pre:b - suf].split())

    for r in doc._.relations:
        r["head_display"] = display(*r["head_span"], r["head"])
        r["tail_display"] = display(*r["tail_span"], r["tail"]) if r["tail_span"][0] >= 0 else r["tail"]

    return {
        "input": text,
        "normalized_text": doc.text,
        "entities": [
            {
                "text": e.text,
                "label": e.label_,
                "lemma": e._.lemma_am,
                "display": display(e.start, e.end, e._.lemma_am),
                "score": e._.score,
                "start_char": e.start_char,
                "end_char": e.end_char,
                "token_start": e.start,
                "token_end": e.end,
                **raw_range(e.start, e.end),
            }
            for e in doc.ents
        ],
        "relations": doc._.relations,
        "sentences": [raw_range(s.start, s.end) for s in doc.sents],
        "tokens": [
            {
                "text": t.text,
                "prefix": t._.prefix,
                "stem": t._.stem,
                "suffix": t._.suffix,
                "bio": (t.ent_iob_ + "-" + t.ent_type_) if t.ent_type_ else "O",
                "raw_start": raw[t.i][0],
                "raw_end": raw[t.i][1],
            }
            for t in doc
        ],
        "latency_ms": round(ms, 1),
    }
