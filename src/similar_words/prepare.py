"""モデルの重みから、ブラウザで検索に使うファイルを作る。

safetensors は先頭に目次があり、必要な行列の位置が分かる。
そのため約1.6GBの全体ではなく、埋め込み行列(約262MB)だけを取得する。
"""

import argparse
import json
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import sentencepiece as spm

from .labels import Labeler, is_noise_input
from .quantize import quantize, rotate, similarity_scale

MODEL = "sbintuitions/sarashina2.2-0.5b"
REVISION = "5fb086c49f49824cfc93f09cc4ed5cd5917bef3d"
TENSOR = "model.embed_tokens.weight"
DEFAULT_DIR = Path("web/public/data")

# 候補は全部をダウンロードするので小さく、入力は使う分だけ取りに行くので細かくする
CANDIDATE_BITS = 3
INPUT_BITS = 4
# 入力用のベクトルを、何トークンずつ1ファイルに分けるか
SHARD_SIZE = 128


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


def save_index(
    out: Path,
    embedding: np.ndarray,
    pieces: list[str],
    scores: list[float],
    special: list[bool],
    labels: list[str | None],
) -> None:
    """ブラウザが読むファイルを書く。読む側は web/src/data.ts。"""
    keep = np.array([label is not None for label in labels])
    centered = embedding - embedding[keep].mean(axis=0)
    norms = np.linalg.norm(centered, axis=1)
    rotated = rotate(centered / np.maximum(norms, 1e-9)[:, None])

    candidates = quantize(rotated[keep], CANDIDATE_BITS)
    inputs = quantize(rotated, INPUT_BITS)
    candidates.tofile(out / "candidates.bin")
    shards = out / "inputs"
    shards.mkdir(exist_ok=True)
    for start in range(0, len(inputs), SHARD_SIZE):
        inputs[start : start + SHARD_SIZE].tofile(shards / f"{start // SHARD_SIZE}.bin")

    np.concatenate([norms, np.array(scores)]).astype("<f4").tofile(out / "numbers.bin")
    vocabulary = {
        "dimensions": rotated.shape[1],
        "candidateBits": CANDIDATE_BITS,
        "inputBits": INPUT_BITS,
        "shardSize": SHARD_SIZE,
        "candidateScale": similarity_scale(rotated[keep], candidates, CANDIDATE_BITS),
        "inputScale": similarity_scale(rotated, inputs, INPUT_BITS),
        "pieces": pieces,
        "labels": labels,
        "special": [i for i, flag in enumerate(special) if flag],
        "noise": [i for i, piece in enumerate(pieces) if special[i] or is_noise_input(piece)],
    }
    (out / "vocabulary.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


def download(name: str, path: Path) -> None:
    with urllib.request.urlopen(_url(name), timeout=60) as response, path.open("wb") as file:
        shutil.copyfileobj(response, file)


def main() -> None:
    parser = argparse.ArgumentParser(description="検索用ファイルを作ります。")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR, help="保存先(既定: web/public/data)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"モデル: {MODEL}")
    # 作ったファイルはモデルの一部を含むので、配布できるようライセンスも一緒に置く
    download("LICENSE", args.out / "LICENSE.txt")
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "tokenizer.model"
        download("tokenizer.model", path)
        tokenizer = spm.SentencePieceProcessor(model_proto=path.read_bytes())
    size = tokenizer.get_piece_size()
    embedding = download_embedding()
    if len(embedding) < size:
        raise RuntimeError("語彙数と埋め込み行列の行数が合いません。")

    print("表示する言葉を選んでいます…")
    pieces = [tokenizer.id_to_piece(i) for i in range(size)]
    special = [
        tokenizer.is_control(i) or tokenizer.is_unknown(i) or tokenizer.is_byte(i)
        for i in range(size)
    ]
    labels = build_labels(pieces, special)
    scores = [tokenizer.get_score(i) for i in range(size)]
    print("データを圧縮しています…")
    save_index(args.out, embedding[:size], pieces, scores, special, labels)
    words = {label for label in labels if label}
    print(f"完了: {size:,} トークンから {len(words):,} 語を候補にしました({args.out})")


if __name__ == "__main__":
    main()
