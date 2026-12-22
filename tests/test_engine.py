import math

import numpy as np
import pytest

from similar_words.engine import SearchEngine


class FakeTokenizer:
    """空白で区切られた語をそのままトークンにする。"""

    def __init__(self, pieces):
        self.pieces = pieces

    def encode(self, text):
        return [self.pieces.index(p) for p in text.split()]

    def id_to_piece(self, id):
        return self.pieces[id]


PIECES = ["<s>", "犬", "猫", "走る", "走って", "ー", "犬の", "山"]
LABELS = [None, "犬", "猫", "走る", "走る", None, "犬", "山"]
VECTORS = np.array(
    [[9, 9], [1, 0], [1, 1], [0, 2], [0.1, 2], [-5, -5], [3, 0.1], [-1, 0]], dtype=np.float32
)


@pytest.fixture
def engine():
    return SearchEngine(VECTORS, LABELS, FakeTokenizer(PIECES))


def test_score_is_cosine_with_mean_of_input_tokens(engine):
    # 犬(1,0) と 走る(0,2) の平均は (0.5, 1)
    _, matches = engine.search("犬 走る", 10)
    r = (0.5, 1.0)
    cos = lambda v: (r[0] * v[0] + r[1] * v[1]) / math.hypot(*r) / math.hypot(*v)
    assert [m.word for m in matches] == ["猫", "山"]
    assert matches[0].score == pytest.approx(cos((1, 1)), abs=1e-6)
    assert matches[1].score == pytest.approx(cos((-1, 0)), abs=1e-6)


def test_variants_are_merged_and_best_score_is_kept(engine):
    _, matches = engine.search("猫", 10)
    runs = [m for m in matches if m.word == "走る"]
    assert len(runs) == 1
    assert runs[0].token == "走って"
    assert [m.rank for m in matches] == list(range(1, len(matches) + 1))
    assert [m.score for m in matches] == sorted((m.score for m in matches), reverse=True)


def test_input_and_special_tokens_are_not_returned(engine):
    _, matches = engine.search("犬", 10)
    assert "犬" not in [m.word for m in matches]
    assert not {"<s>", "ー"} & {m.token for m in matches}


def test_noise_fragment_does_not_change_the_result(engine):
    tokens, matches = engine.search("犬 ー", 10)
    assert [t.used for t in tokens] == [True, False]
    assert matches == engine.search("犬", 10)[1]


def test_input_made_only_of_noise_still_works(engine):
    tokens, matches = engine.search("ー", 3)
    assert tokens[0].used
    assert len(matches) == 3


def test_limit(engine):
    assert len(engine.search("山", 2)[1]) == 2


def test_only_top_words_get_a_direction_on_the_map(engine, monkeypatch):
    monkeypatch.setattr("similar_words.engine.MAP_SIZE", 2)
    _, matches = engine.search("猫", 10)
    assert [m.direction is not None for m in matches] == [True, True, False][: len(matches)]
