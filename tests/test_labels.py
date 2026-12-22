import numpy as np
import pytest

from similar_words.labels import Labeler, is_noise_input
from similar_words.prepare import bf16_to_float32, build_labels


@pytest.fixture(scope="module")
def labeler():
    return Labeler()


@pytest.mark.parametrize(
    ("piece", "expected"),
    [
        ("犬", "犬"),
        ("犬の", "犬"),
        ("の音楽", "音楽"),
        ("走って", "走る"),
        ("走っている", "走る"),
        ("食べられる", "食べる"),
        ("寒くて", "寒い"),
        ("綺麗な", "綺麗"),
        ("豊臣秀吉", "豊臣秀吉"),
        ("人工知能", "人工知能"),
        ("ＡＩ", "ai"),
        ("▁apple", "apple"),
        ("tronauts", None),
        ("雨が降って", None),
        ("という", None),
        ("この", None),
        ("の", None),
        ("ー", None),
        ("123", None),
        ("【", None),
        ("на", None),
    ],
)
def test_label(labeler, piece, expected):
    assert labeler.label(piece, {"▁ＡＩ", "▁apple"}) == expected


def test_special_tokens_have_no_label():
    assert build_labels(["<s>", "犬"], [True, False]) == [None, "犬"]


@pytest.mark.parametrize("piece", ["ー", "▁", "、", "の"])
def test_noise(piece):
    assert is_noise_input(piece)


@pytest.mark.parametrize("piece", ["猫", "▁a", "夏の", "5"])
def test_not_noise(piece):
    assert not is_noise_input(piece)


def test_bf16():
    values = np.array([1.0, -2.5, 0.0, 0.15625], dtype=np.float32)
    raw = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    assert bf16_to_float32(raw, [2, 2]).tolist() == [[1.0, -2.5], [0.0, 0.15625]]
