import pytest

from scripts.generate_data import passes_safety


@pytest.mark.parametrize(
    "text,expected",
    [
        ("This is a normal sentence", True),
        ("The slur should be flagged", False),
        ("Minor explicit content", False),
    ],
)
def test_passes_safety(text: str, expected: bool) -> None:
    assert passes_safety(text) is expected