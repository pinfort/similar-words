/** 検索用ファイルの読み込み。作る側は src/similar_words/prepare.py。 */
import type { SearchData } from "./search";
import { PackedVectors } from "./vectors";

interface Vocabulary {
  dimensions: number;
  candidateBits: number;
  inputBits: number;
  shardSize: number;
  candidateScale: number;
  inputScale: number;
  pieces: string[];
  labels: (string | null)[];
  special: number[];
  noise: number[];
}

async function get(url: string): Promise<globalThis.Response> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
}

/** 大きさの分かっているファイルを、進み具合を知らせながら読む。 */
async function getBytes(
  url: string,
  size: number,
  onProgress: (ratio: number) => void,
): Promise<Uint8Array> {
  const reader = (await get(url)).body!.getReader();
  const bytes = new Uint8Array(size);
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > size) throw new Error(`${url}: 大きさが合いません`);
    bytes.set(value, received);
    received += value.length;
    onProgress(received / size);
  }
  if (received !== size) throw new Error(`${url}: 途中で切れました`);
  return bytes;
}

export async function loadSearchData(
  base: string,
  onProgress: (ratio: number) => void,
): Promise<SearchData> {
  const [vocabulary, numbers] = await Promise.all([
    get(`${base}vocabulary.json`).then((response) => response.json() as Promise<Vocabulary>),
    get(`${base}numbers.bin`).then(async (response) => new Float32Array(await response.arrayBuffer())),
  ]);
  const { dimensions, candidateBits, inputBits, shardSize, labels, pieces } = vocabulary;
  const rows = labels.filter((label) => label !== null).length;
  const size = (rows * dimensions * candidateBits) / 8;
  const candidates = await getBytes(`${base}candidates.bin`, size, onProgress);

  const shards = new Map<number, Promise<PackedVectors>>();
  const shard = (index: number): Promise<PackedVectors> => {
    let loading = shards.get(index);
    if (!loading) {
      loading = get(`${base}inputs/${index}.bin`)
        .then((response) => response.arrayBuffer())
        .then((buffer) => new PackedVectors(new Uint8Array(buffer), dimensions, inputBits));
      // 失敗を覚えたままにせず、次の検索で取り直せるようにする
      loading.catch(() => shards.delete(index));
      shards.set(index, loading);
    }
    return loading;
  };

  return {
    pieces,
    labels,
    special: vocabulary.special,
    noise: vocabulary.noise,
    norms: numbers.subarray(0, pieces.length),
    scores: numbers.subarray(pieces.length),
    candidates: new PackedVectors(candidates, dimensions, candidateBits),
    scale: vocabulary.candidateScale * vocabulary.inputScale,
    inputVector: async (id) => (await shard(Math.floor(id / shardSize))).row(id % shardSize),
  };
}
