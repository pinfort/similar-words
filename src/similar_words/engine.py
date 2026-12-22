"""代表ベクトルと全候補のコサイン類似度を計算する。"""

import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from .labels import is_noise_input, normalize
from .layout import directions

# 地図に置く候補の数。これより下位は一覧だけに出す
MAP_SIZE = 40


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def id_to_piece(self, id: int) -> str: ...


@dataclass(frozen=True)
class InputToken:
    id: int
    text: str
    used: bool


@dataclass(frozen=True)
class Match:
    rank: int
    word: str
    token: str
    token_id: int
    score: float
    direction: float | None = None  # 地図での方向。真上が0、時計回りに1で一周


def _show(piece: str) -> str:
    return piece.replace("▁", " ").strip() or "␣"


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


class SearchEngine:
    def __init__(
        self, embedding: np.ndarray, labels: list[str | None], tokenizer: Tokenizer
    ) -> None:
        if len(embedding) != len(labels):
            raise ValueError("埋め込み行列と表示名の数が合いません。")
        self._embedding = embedding
        self._labels = labels
        self._tokenizer = tokenizer
        self._ids = np.array([i for i, label in enumerate(labels) if label is not None])
        self._candidates = _unit(embedding[self._ids].astype(np.float32))

    @classmethod
    def load(cls, directory: Path) -> "SearchEngine":
        import sentencepiece as spm

        # 全行列は入力の数行を読むだけなので、メモリに載せずに参照する
        embedding = np.load(directory / "embedding.npy", mmap_mode="r")
        labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
        tokenizer = spm.SentencePieceProcessor(model_file=str(directory / "tokenizer.model"))
        return cls(embedding, labels, tokenizer)

    def tokenize(self, text: str) -> list[InputToken]:
        ids = self._tokenizer.encode(text)
        pieces = [self._tokenizer.id_to_piece(i) for i in ids]
        used = [not is_noise_input(piece) for piece in pieces]
        if not any(used):  # 断片しかない入力は、そのまま全部使う
            used = [True] * len(ids)
        return [
            InputToken(i, _show(piece), flag)
            for i, piece, flag in zip(ids, pieces, used, strict=True)
        ]

    def search(self, query: str, limit: int) -> tuple[list[InputToken], list[Match]]:
        text = unicodedata.normalize("NFKC", query).strip()
        tokens = self.tokenize(text)
        used = [token.id for token in tokens if token.used]
        if not used:
            return tokens, []

        representative = _unit(self._embedding[used].astype(np.float32).mean(axis=0))
        scores = self._candidates @ representative

        # 入力そのものと、その活用形は結果に出さない
        seen = {normalize(text)} | {self._labels[i] for i in used}
        matches: list[Match] = []
        rows: list[int] = []
        for row in np.argsort(-scores):
            token_id = int(self._ids[row])
            word = self._labels[token_id]
            if word in seen:
                continue
            seen.add(word)
            token = _show(self._tokenizer.id_to_piece(token_id))
            matches.append(Match(len(matches) + 1, word, token, token_id, float(scores[row])))
            rows.append(int(row))
            if len(matches) == limit:
                break

        placed = directions(self._candidates[rows[:MAP_SIZE]], representative)
        for i, direction in enumerate(placed):
            matches[i] = replace(matches[i], direction=float(direction))
        return tokens, matches
