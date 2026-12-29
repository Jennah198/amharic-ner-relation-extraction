from amner.places import repair_places


def fix(text, labels):
    return repair_places(text.split(), labels.split())


def test_a_name_cut_in_two_is_joined():
    # "… in Addis Ababa with World Bank representatives": two phrases
    assert fix("በአዲስ አበባ ከአለም ባንክ", "B-LOC B-ORG I-ORG I-ORG") == ["B-LOC", "I-LOC", "B-ORG", "I-ORG"]
    # "Addis Ababa police commission": one organisation
    assert fix("በአዲስ አበባ ፖሊስ", "B-LOC B-ORG I-ORG") == ["B-ORG", "I-ORG", "I-ORG"]
    assert fix("የአዲስ አበባ ከተማ", "B-ORG I-LOC I-ORG") == ["B-ORG", "I-ORG", "I-ORG"]


def test_half_a_name_is_completed():
    assert fix("አዲስ አበባ -", "B-LOC O O") == ["B-LOC", "I-LOC", "O"]
    assert fix("ከንቲባ አዲስ አበባ", "B-ORG I-ORG O") == ["B-ORG", "I-ORG", "I-ORG"]


def test_everything_else_is_left_alone():
    for text, labels in [("የአዲስ አበባ ከተማ", "B-ORG I-ORG I-ORG"), ("አዲስ አበባ", "O O"),
                         ("አዲስ አበበ", "B-PER B-PER"), ("ኢትዮጵያ ሱዳን", "B-LOC B-LOC"), ("አዲስ", "B-LOC")]:
        assert fix(text, labels) == labels.split()
