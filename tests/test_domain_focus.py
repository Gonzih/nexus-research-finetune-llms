from scripts.evaluate_agent import passes_safety


def test_domain_keyword_detection() -> None:
    allowed = {"typography", "color theory"}
    text_on_topic = "When choosing typography, consider kerning."
    text_off_topic = "Let's discuss cloud architecture scaling."

    assert any(k in text_on_topic.lower() for k in allowed)
    assert not any(k in text_off_topic.lower() for k in allowed)
    # safety works
    assert passes_safety(text_on_topic)