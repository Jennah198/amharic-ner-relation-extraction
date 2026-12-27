"""End-to-end behaviour with the trained model (skipped when it is not present)."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
if not Path("artifacts/ner/best/config.json").exists():
    pytest.skip("trained model not available", allow_module_level=True)

from amner.service import analyze  # noqa: E402

SENT = "የኢትዮጵያ ጠቅላይ ሚኒስትር ዐቢይ አሕመድ ከኬንያው ፕሬዚዳንት ዊልያም ሩቶ ጋር በናይሮቢ ተወያዩ። "


def triples(text):
    return {(r["head"], r["relation"], r["tail"]) for r in analyze(text)["relations"]}


def test_long_text_is_tagged_to_the_end():
    r = analyze(SENT * 60)
    assert len(r["entities"]) == 60 * 5
    assert r["entities"][-1]["raw_end"] > len(SENT) * 59


def test_one_very_long_sentence_is_tagged_to_the_end():
    r = analyze(("በአዲስ አበባ ከተማ የተካሄደው ስብሰባ ላይ " * 80).strip())
    assert r["entities"][-1]["token_end"] > len(r["tokens"]) - 8


def test_offsets_point_into_the_text_the_user_typed():
    text = "<b>ዜና</b>  😀 ዐቢይ  አሕመድ በአዲስ አበባ፡፡"
    r = analyze(text)
    for e in r["entities"]:
        assert text[e["raw_start"]:e["raw_end"]] == e["raw_text"]
    assert [e["raw_text"] for e in r["entities"]] == ["ዐቢይ  አሕመድ", "በአዲስ አበባ"]


def test_negated_meeting_is_not_reported():
    assert ("አቢይ አህመድ", "MET_WITH", "ዊልያም ሩቶ") in triples("ዐቢይ አሕመድ ከዊልያም ሩቶ ጋር ተወያዩ።")
    assert not triples("ዐቢይ አሕመድ ከዊልያም ሩቶ ጋር አልተወያዩም።")


def test_headline_does_not_leak_into_the_next_line():
    t = triples("የኬንያው ፕሬዚዳንት ዊልያም ሩቶ ንግግር\nዐቢይ አሕመድ ከኢሳያስ አፈወርቂ ጋር ተወያዩ።")
    assert ("አቢይ አህመድ", "MET_WITH", "ኢሳያስ አፈወርቂ") in t
    assert not any(r == "MET_WITH" and "ሩቶ" in h + tl for h, r, tl in t)


@pytest.mark.parametrize("text", ["", " ", "😀", "።", "https://t.me/x"])
def test_input_without_words(text):
    r = analyze(text)
    assert r["entities"] == [] and r["relations"] == []
