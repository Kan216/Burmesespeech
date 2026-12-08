from burmese_tts.text import PAUSE, Frontend, Vocab, normalize, split_clauses


def test_normalize_maps_myanmar_digits_and_collapses_space():
    assert normalize("၂၀၂၆   ခုနှစ်") == "2026 ခုနှစ်"


def test_split_clauses_turns_punctuation_into_pause():
    clauses = split_clauses("မင်္ဂလာပါ။ ကျေးဇူးတင်ပါတယ်!")
    assert clauses == ["မင်္ဂလာပါ", PAUSE, "ကျေးဇူးတင်ပါတယ်", PAUSE]


def test_frontend_produces_ipa_with_pauses():
    ipa = Frontend().to_ipa("ကျေးဇူးတင်ပါတယ်။")
    assert ipa.strip()
    assert ipa.endswith(PAUSE)
    assert "  " not in ipa


def test_vocab_roundtrip_and_unknown_maps_to_unk():
    vocab = Vocab.from_ipa_strings(["ab _"])
    assert vocab.encode("ab")[0] != vocab.index["<unk>"]
    assert vocab.encode("z") == [vocab.index["<unk>"]]
    assert Vocab.from_json(vocab.to_json()).symbols == vocab.symbols


def test_long_clause_does_not_crash_espeak():
    # this sentence aborted the process when sent to espeak as one call
    from burmese_tts.text import Frontend

    text = ("ဘယ်သူကမှ ဖွင့်လှစ်ကြည့်ဖို့ မကြိုးစားရဲသလို ဘာသာရေးအရလည်း ဘယ်တော့မှ "
            "မဖွင့်သင့်တဲ့ နေရာတစ်ခုအဖြစ် ထိန်းသိမ်းထားခဲ့ကြပါတယ်။")
    assert len(Frontend().to_ipa(text).split()) > 10
