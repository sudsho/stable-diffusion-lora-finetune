"""Smoke tests for the prompt template helpers."""
import pytest

from src.prompt_templates import CAT_TEMPLATES, category, render, render_all


def test_render_substitutes_token_and_subject():
    out = render("a photo of a {token} {subject}", token="sks", subject="cat")
    assert out == "a photo of a sks cat"


def test_render_all_returns_one_per_template():
    rendered = render_all(CAT_TEMPLATES)
    assert len(rendered) == len(CAT_TEMPLATES)
    for r in rendered:
        assert "sks cat" in r


def test_render_custom_subject():
    rendered = render_all(CAT_TEMPLATES, token="zwz", subject="dog")
    assert all("zwz dog" in r for r in rendered)


def test_category_known():
    out = category("cat")
    assert out is CAT_TEMPLATES


def test_category_unknown_raises():
    with pytest.raises(KeyError):
        category("does-not-exist")
