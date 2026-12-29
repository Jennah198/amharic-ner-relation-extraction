from collections import Counter

from amner.morphology import MorphAnalyzer
from amner.normalize import normalize
from amner.relations import RelationExtractor, trigger_in

AN = MorphAnalyzer(freq=Counter({"ኢትዮጵያ": 100, "ኬንያ": 50, "ሱዳን": 30, "ቱሉ": 5}))
REX = RelationExtractor(analyzer=AN)


def ents(tokens, spec):
    out, used = [], set()
    for surf, lab in spec:
        tgt = normalize(surf).split()
        for i in range(len(tokens)):
            if tokens[i:i + len(tgt)] == tgt and i not in used:
                used.add(i)
                out.append({"token_start": i, "token_end": i + len(tgt), "label": lab})
                break
    return out


def triples(text, spec):
    toks = normalize(text).split()
    return {(r.head, r.relation, r.tail) for r in REX.extract(toks, ents(toks, spec))}


def test_title_apposition_and_meeting():
    t = triples("የኢትዮጵያ ጠቅላይ ሚኒስትር ዐቢይ አሕመድ ከኬንያው ፕሬዚዳንት ዊልያም ሩቶ ጋር በናይሮቢ ተወያዩ ።",
                [("የኢትዮጵያ", "LOC"), ("ዐቢይ አሕመድ", "PER"), ("ከኬንያው", "LOC"),
                 ("ዊልያም ሩቶ", "PER"), ("በናይሮቢ", "LOC")])
    assert ("አቢይ አህመድ", "LEADER_OF", "ኢትዮጵያ") in t
    assert ("ዊልያም ሩቶ", "LEADER_OF", "ኬንያ") in t
    assert ("አቢይ አህመድ", "MET_WITH", "ዊልያም ሩቶ") in t
    # the venue (በናይሮቢ) and the polity (ኬንያ) are not meeting participants
    assert not any(r == "MET_WITH" and "ናይሮቢ" in (h + tl) for h, r, tl in t)
    assert not any(r == "MET_WITH" and tl == "ኬንያ" for h, r, tl in t)


def test_coordinated_agreement():
    t = triples("ኢትዮጵያ እና ሱዳን በድንበር ጉዳይ ላይ ስምምነት ተፈራረሙ ።", [("ኢትዮጵያ", "LOC"), ("ሱዳን", "LOC")])
    assert ("ኢትዮጵያ", "AGREEMENT_WITH", "ሱዳን") in t


def test_fused_suffix_trigger():
    assert trigger_in("ጦርነቱ", "ጦርነት")     # ት + u -> ቱ
    assert not trigger_in("ጦማሪ", "ጦርነት")


TWO = [("ኢትዮጵያ", "LOC"), ("ኤርትራ", "LOC")]


def test_negation_blocks_the_relation():
    assert not triples("ኢትዮጵያ እና ኤርትራ ስምምነት አልተፈራረሙም ።", TWO)
    assert not triples("ኢትዮጵያ እና ኤርትራ ስምምነት ላይ አልደረሱም ።", TWO)
    people = [("ዐቢይ አሕመድ", "PER"), ("ከዊልያም ሩቶ", "PER")]
    assert not triples("ዐቢይ አሕመድ ከዊልያም ሩቶ ጋር ውይይት አላደረጉም ።", people)
    assert triples("ዐቢይ አሕመድ ከዊልያም ሩቶ ጋር ውይይት አደረጉ ።", people)


def test_ended_conflict_is_not_a_conflict():
    assert not triples("ኢትዮጵያ እና ኤርትራ ጦርነት አቆሙ ።", TWO)
    assert ("ኢትዮጵያ", "CONFLICT_WITH", "ኤርትራ") in triples("ኢትዮጵያ እና ኤርትራ ጦርነት ጀመሩ ።", TWO)


def test_former_office_holder_is_not_the_leader():
    assert not triples("የቀድሞው የኬንያ ፕሬዚዳንት ኡሁሩ ኬንያታ ተናገሩ ።", [("የኬንያ", "LOC"), ("ኡሁሩ ኬንያታ", "PER")])


def test_negation_in_another_clause_does_not_count():
    t = triples("ዐቢይ አሕመድ ከዊልያም ሩቶ ጋር ስላደረጉት ውይይት በተመለከተ ዝርዝር ነገር አልገለጹም ።",
                [("ዐቢይ አሕመድ", "PER"), ("ከዊልያም ሩቶ", "PER")])
    assert "MET_WITH" in {r for _, r, _ in t}


def test_taking_office():
    who = [("ደራርቱ ቱሉ", "PER"), ("የኢትዮጵያ", "LOC")]
    want = {("ደራርቱ ቱሉ", "HOLDS_TITLE", "ፕሬዚዳንት"), ("ደራርቱ ቱሉ", "LEADER_OF", "ኢትዮጵያ")}
    for end in ["ሆና ተመርጣለች", "ሆነው በድጋሚ ተመረጡ", "ሆነች", "ናት"]:
        assert triples(f"ደራርቱ ቱሉ የኢትዮጵያ ፕሬዚዳንት {end} ።", who) == want
    assert triples("ምክር ቤቱ ደራርቱ ቱሉን የኢትዮጵያ ፕሬዚዳንት አድርጎ መረጠ ።",
                   [("ደራርቱ ቱሉን", "PER"), ("የኢትዮጵያ", "LOC")]) == want


def test_a_long_title_is_reported_once():
    t = triples("ዐቢይ አሕመድ የኢትዮጵያ ጠቅላይ ሚኒስትር ሆነው ተሾሙ ።", [("ዐቢይ አሕመድ", "PER"), ("የኢትዮጵያ", "LOC")])
    assert t == {("አቢይ አህመድ", "HOLDS_TITLE", "ጠቅላይ ሚኒስትር"), ("አቢይ አህመድ", "LEADER_OF", "ኢትዮጵያ")}


def test_not_taking_office():
    who = [("ደራርቱ ቱሉ", "PER"), ("የኢትዮጵያ", "LOC")]
    for end in ["ፕሬዚዳንት ሆነው አልተመረጡም", "ፕሬዚዳንት ነበሩ", "ፕሬዚዳንት አይደሉም", "ምክትል ፕሬዚዳንት ሆነው ተመረጡ"]:
        assert not triples(f"ደራርቱ ቱሉ የኢትዮጵያ {end} ።", who)
    # the person met on the way is not the one who took office
    t = triples("ሊዝ ትረስ ከንግሥት ኤልዛቤጥ ጋር ተገናኝተው ጠቅላይ ሚኒስትር ሆኑ ።", [("ሊዝ ትረስ", "PER"), ("ኤልዛቤጥ", "PER")])
    assert {h for h, r, _ in t if r == "HOLDS_TITLE"} == {"ሊዝ ትረስ"}


def test_a_title_does_not_jump_to_the_next_person():
    t = triples("የኢትዮጵያ ፕሬዚዳንት ዐቢይ አሕመድ ከሐሰን ሼክ ጋር ተወያዩ ።",
                [("የኢትዮጵያ", "LOC"), ("ዐቢይ አሕመድ", "PER"), ("ከሐሰን ሼክ", "PER")])
    assert {h for h, r, _ in t if r in ("LEADER_OF", "HOLDS_TITLE")} == {"አቢይ አህመድ"}
    assert any(r == "MET_WITH" for _, r, _ in t)
