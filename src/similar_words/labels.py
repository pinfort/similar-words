"""トークンを、画面に出す言葉へ変換する。

語彙には「犬の」「走って」のような形や、語の断片、記号が混ざっている。
ここで助詞や活用を落として基本形にそろえ、言葉として見せられないものを除く。
"""

import re
import unicodedata
from collections.abc import Callable

SPACE = "▁"

_LATIN = re.compile(r"[a-z][a-z'\-]*")
_KANA_ONE = re.compile(r"[ぁ-ゖァ-ヺー]")
_JAPANESE = re.compile(r"[ぁ-ゖァ-ヺ一-鿿々]")

# 言葉の前後に付くだけで、それ自体は意味の中心にならない品詞
_FUNCTION_POS = {"助詞", "助動詞", "補助記号", "空白", "記号"}
# 単独で候補に出しても「関連語」にならない品詞
_SKIP_ALONE = {"連体詞", "接続詞", "感動詞"}
# 文のつなぎに使われるだけで、言葉としての意味が薄い動詞
_LIGHT_VERBS = {"いう", "いる", "ある", "する", "なる", "くる", "いく", "できる", "おる", "しまう"}
_NOUN_POS = {"名詞", "接頭辞", "接尾辞", "代名詞", "形状詞"}


def normalize(text: str) -> str:
    """全角・半角、大文字・小文字の違いをなくす。"""
    return unicodedata.normalize("NFKC", text).casefold().strip()


def piece_text(piece: str) -> str:
    return normalize(piece.replace(SPACE, " "))


def is_noise_input(piece: str) -> bool:
    """入力を分割したときに出る、意味を持たない断片かどうか。

    例: 「再生可能エネルギー」の末尾だけが分かれた「ー」。
    """
    text = piece_text(piece)
    return not any(c.isalnum() and c != "ー" for c in text) or bool(
        _KANA_ONE.fullmatch(text)
    )


class Labeler:
    def __init__(self) -> None:
        from sudachipy import Dictionary, SplitMode

        self._tokenize: Callable = Dictionary().tokenizer(mode=SplitMode.C).tokenize

    def label(self, piece: str, vocabulary: set[str]) -> str | None:
        """候補として表示する言葉を返す。表示に向かなければ None。"""
        text = piece_text(piece)
        if not text or not any(c.isalpha() for c in text):
            return None
        if _LATIN.fullmatch(text):
            return self._latin(piece, text, vocabulary)
        if not _JAPANESE.search(text) or _KANA_ONE.fullmatch(text):
            return None
        return self._japanese(text)

    @staticmethod
    def _latin(piece: str, text: str, vocabulary: set[str]) -> str | None:
        # 語頭の印「▁」が付く形が語彙にない英字は、単語の途中の断片とみなす
        if len(text) < 2:
            return None
        if piece.startswith(SPACE) or SPACE + piece in vocabulary:
            return text
        return None

    def _japanese(self, text: str) -> str | None:
        words = list(self._tokenize(text))
        while words and words[0].part_of_speech()[0] in _FUNCTION_POS:
            words.pop(0)

        # 語尾の助詞・助動詞と、「走っている」の「いる」のような補助動詞を落とす
        while len(words) > 1:
            pos = words[-1].part_of_speech()
            helper = (
                pos[0] == "動詞"
                and pos[1] == "非自立可能"
                and words[-2].part_of_speech()[0] in ("助詞", "助動詞")
            )
            if pos[0] not in _FUNCTION_POS and not helper:
                break
            words.pop()
        if not words:
            return None

        if len(words) == 1:
            word = words[0]
            if word.part_of_speech()[0] in _FUNCTION_POS | _SKIP_ALONE:
                return None
            label = word.dictionary_form()
            if label in _LIGHT_VERBS:
                return None
        elif all(w.part_of_speech()[0] in _NOUN_POS for w in words):
            label = "".join(w.surface() for w in words)
        else:
            return None  # 「雨が降って」のような句
        label = normalize(label)
        return None if _KANA_ONE.fullmatch(label) else label
