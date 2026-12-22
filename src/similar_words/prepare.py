"""モデルの重みから、検索に使うファイルを作る。

safetensors は先頭に目次があり、必要な行列の位置が分かる。
そのため約1.6GBの全体ではなく、埋め込み行列(約262MB)だけを取得する。
"""

import argparse
import json
import shutil
import struct
import urllib.request
from pathlib import Path

import numpy as np
import sentencepiece as spm

from .labels import Labeler

MODEL = "sbintuitions/sarashina2.2-0.5b"
REVISION = "5fb086c49f49824cfc93f09cc4ed5cd5917bef3d"
TENSOR = "model.embed_tokens.weight"
DEFAULT_DIR = Path("data")


def _url(name: str) -> str:
    return f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"


def _open_range(url: str, start: int, end: int):
    """[start, end) バイトを要求する。"""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    response = urllib.request.urlopen(request, timeout=60)
    if response.status != 206:
        raise RuntimeError(f"部分ダウンロードに対応していない応答です: {response.status}")
    return response


def _read_range(url: str, start: int, end: int) -> bytes:
    with _open_range(url, start, end) as response:
        data = response.read()
    if len(data) != end - start:
        raise RuntimeError("ダウンロードが途中で切れました。もう一度実行してください。")
    return data


def bf16_to_float32(raw: bytes, shape: list[int]) -> np.ndarray:
    """bfloat16 は float32 の上位16ビットと同じ並び。"""
    upper = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (upper << 16).view(np.float32).reshape(shape)


def download_embedding() -> np.ndarray:
    url = _url("model.safetensors")
    header_size = struct.unpack("<Q", _read_range(url, 0, 8))[0]
    header = json.loads(_read_range(url, 8, 8 + header_size))
    info = header[TENSOR]
    if info["dtype"] != "BF16":
        raise RuntimeError(f"想定外の数値形式です: {info['dtype']}")
    start, end = (8 + header_size + offset for offset in info["data_offsets"])

    total = end - start
    raw = bytearray()
    with _open_range(url, start, end) as response:
        while chunk := response.read(8 << 20):
            raw += chunk
            print(f"\r埋め込み行列: {len(raw) / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if len(raw) != total:
        raise RuntimeError("ダウンロードが途中で切れました。もう一度実行してください。")
    return bf16_to_float32(bytes(raw), info["shape"])


def build_labels(pieces: list[str], is_special: list[bool]) -> list[str | None]:
    labeler = Labeler()
    vocabulary = set(pieces)
    return [
        None if special else labeler.label(piece, vocabulary)
        for piece, special in zip(pieces, is_special, strict=True)
    ]


def save_index(out: Path, embedding: np.ndarray, labels: list[str | None]) -> None:
    """全候補の平均ベクトルを引いて保存する。"""
    keep = np.array([label is not None for label in labels])
    centered = embedding - embedding[keep].mean(axis=0)
    np.save(out / "embedding.npy", centered.astype(np.float16))
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="検索用ファイルを作ります。")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR, help="保存先(既定: data)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"モデル: {MODEL}")
    tokenizer_path = args.out / "tokenizer.model"
    with urllib.request.urlopen(_url("tokenizer.model"), timeout=60) as response:
        with tokenizer_path.open("wb") as file:
            shutil.copyfileobj(response, file)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    size = tokenizer.get_piece_size()
    embedding = download_embedding()
    if len(embedding) < size:
        raise RuntimeError("語彙数と埋め込み行列の行数が合いません。")

    print("表示する言葉を選んでいます…")
    pieces = [tokenizer.id_to_piece(i) for i in range(size)]
    special = [
        tokenizer.is_control(i)
        or tokenizer.is_unknown(i)
        or tokenizer.is_byte(i)
        or (pieces[i].startswith("<") and pieces[i].endswith(">"))
        for i in range(size)
    ]
    labels = build_labels(pieces, special)
    save_index(args.out, embedding[:size], labels)
    words = {label for label in labels if label}
    print(f"完了: {size:,} トークンから {len(words):,} 語を候補にしました({args.out})")


if __name__ == "__main__":
    main()
