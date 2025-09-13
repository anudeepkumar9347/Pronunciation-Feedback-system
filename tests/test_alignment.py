from backend.app import align_phonemes, summarize_alignment


def test_align_exact_match():
    ref = ["B", "EH", "T", "ER"]
    hyp = ["B", "EH", "T", "ER"]
    res = align_phonemes(ref, hyp)
    assert res.score == 1.0
    s = summarize_alignment(res)
    assert "B" in s and "ER" in s


def test_align_with_substitution():
    ref = ["B", "EH", "T", "ER"]
    hyp = ["B", "IY", "T", "ER"]
    res = align_phonemes(ref, hyp)
    assert 0.0 < res.score < 1.0
    ops = [op for op, _, _ in res.ops]
    assert "~" in ops
