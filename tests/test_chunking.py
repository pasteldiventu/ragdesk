import pytest

from app.chunking import normalize, split_text


def test_empty_text_has_no_chunks():
    assert split_text("   \n\n  ") == []


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_paragraphs_are_merged_up_to_chunk_size():
    text = "\n\n".join(["a" * 30, "b" * 30, "c" * 30])
    chunks = split_text(text, chunk_size=70, overlap=0)
    assert chunks == ["a" * 30 + "\n\n" + "b" * 30, "c" * 30]


def test_no_chunk_is_longer_than_chunk_size():
    words = " ".join(f"word{i}" for i in range(2000))
    text = words + "\n\n" + "short paragraph\n\n" + words
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert chunks
    assert all(len(c) <= 200 for c in chunks)


def test_long_paragraph_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = split_text(text, chunk_size=100, overlap=30)
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.split()[-1] in current.split()[:10]


def test_every_word_is_kept():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = split_text(text, chunk_size=120, overlap=20)
    seen = {w for c in chunks for w in c.split()}
    assert seen == set(text.split())


def test_normalize_collapses_blank_lines():
    assert normalize("a\r\n\r\n\r\n\r\nb  \n") == "a\n\nb"


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)
