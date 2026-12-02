from app.services.language import detect_language


def test_detects_supported_prompt_languages():
    assert detect_language("What is the capital of France?") == "en"
    assert detect_language("Quelle est la capitale de la France ?") == "fr"
    assert detect_language("フランスの首都は何ですか？") == "ja"
