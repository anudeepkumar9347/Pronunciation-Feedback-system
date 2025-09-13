from backend.app import PhonemeUtils


def test_text_to_phonemes_basic():
    pu = PhonemeUtils()
    phones = pu.text_to_phonemes("cat")
    assert isinstance(phones, list)
    assert all(isinstance(p, str) for p in phones)


def test_strip_stress():
    pu = PhonemeUtils()
    assert pu.strip_stress("AH0") == "AH"
    assert pu.strip_stress("IY1") == "IY"
    assert pu.strip_stress("S") == "S"
