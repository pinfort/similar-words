import json

import numpy as np
import pytest

from similar_words.prepare import save_index
from similar_words.quantize import dequantize, quantize, rotate, similarity_scale


def unit(rows):
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture
def vectors():
    return unit(np.random.default_rng(0).normal(size=(200, 256))).astype(np.float32)


def test_rotation_keeps_angles(vectors):
    rotated = rotate(vectors)
    np.testing.assert_allclose(rotated @ rotated.T, vectors @ vectors.T, atol=1e-5)


@pytest.mark.parametrize(("bits", "closeness"), [(2, 0.92), (3, 0.97), (4, 0.99)])
def test_quantized_vectors_stay_close(vectors, bits, closeness):
    packed = quantize(vectors, bits)
    assert packed.shape == (200, 256 // 8 * bits)
    assert (vectors * dequantize(packed, bits)).sum(axis=1).mean() > closeness


def test_bits_are_stored_from_the_top_plane():
    # 3ビットの符号は、大きな負が0(000)、大きな正が7(111)
    packed = quantize(np.array([[9, -9, 9, -9, 9, -9, 9, -9]], dtype=np.float32), 3)
    codes = np.unpackbits(packed).reshape(3, 8)
    assert codes[0].tolist() == [1, 0] * 4


def test_scale_restores_similarity(vectors):
    near = unit(vectors + 0.05 * np.random.default_rng(1).normal(size=vectors.shape))
    a, b = quantize(vectors, 3), quantize(near, 4)
    scale = similarity_scale(vectors, a, 3) * similarity_scale(near, b, 4)
    rough = (dequantize(a, 3) * dequantize(b, 4)).sum(axis=1) * scale
    assert rough.mean() == pytest.approx((vectors * near).sum(axis=1).mean(), abs=0.01)


def test_saved_files(tmp_path):
    embedding = np.random.default_rng(0).normal(size=(130, 16)).astype(np.float32)
    pieces = ["<s>", "ー", *(f"語{i}" for i in range(128))]
    labels = [None, None, *pieces[2:]]
    save_index(tmp_path, embedding, pieces, [0.0] * 130, [True] + [False] * 129, labels)
    vocabulary = json.loads((tmp_path / "vocabulary.json").read_text(encoding="utf-8"))
    assert vocabulary["noise"] == [0, 1]
    assert vocabulary["special"] == [0]
    assert (tmp_path / "candidates.bin").stat().st_size == 128 * 16 // 8 * 3
    assert (tmp_path / "inputs/0.bin").stat().st_size == 128 * 16 // 8 * 4
    assert (tmp_path / "inputs/1.bin").stat().st_size == 2 * 16 // 8 * 4
    assert (tmp_path / "numbers.bin").stat().st_size == 130 * 2 * 4
