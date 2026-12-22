/** 代表ベクトルと全候補のコサイン類似度を計算する。 */
import { directions } from "./layout";
import { Tokenizer } from "./tokenizer";
import type { Match, SearchResult, Token } from "./types";
import { normalizeLength, type PackedVectors } from "./vectors";

/** 地図に置く候補の数。これより下位は一覧だけに出す */
const MAP_SIZE = 40;

export interface SearchData {
  pieces: string[];
  /** トークンごとの、表示する言葉。候補にしないものは null */
  labels: (string | null)[];
  special: number[];
  /** 入力に出ても計算に使わないトークン */
  noise: number[];
  /** トークンごとの、分割に使うスコア */
  scores: Float32Array;
  /** トークンごとの、丸める前のベクトルの長さ */
  norms: Float32Array;
  /** labels が null でないトークンのベクトル。トークンIDの順 */
  candidates: PackedVectors;
  /** 丸めの誤差で小さめに出る類似度を戻す倍率 */
  scale: number;
  /** 入力に使うトークンの、細かく丸めたベクトル */
  inputVector: (id: number) => Promise<Float32Array>;
}

function show(piece: string): string {
  return piece.replaceAll("▁", " ").trim() || "␣";
}

export class SearchEngine {
  private readonly tokenizer: Tokenizer;
  private readonly special: Set<number>;
  private readonly noise: Set<number>;
  /** 候補の行番号からトークンIDを引く表 */
  private readonly ids: number[] = [];

  constructor(private readonly data: SearchData) {
    this.tokenizer = new Tokenizer(data.pieces, data.scores, data.special);
    this.special = new Set(data.special);
    this.noise = new Set(data.noise);
    data.labels.forEach((label, id) => {
      if (label !== null) this.ids.push(id);
    });
    if (this.ids.length !== data.candidates.rows) {
      throw new Error("候補のベクトルと表示名の数が合いません");
    }
  }

  tokenize(text: string): Token[] {
    const ids = this.tokenizer.encode(text);
    // 断片しかない入力は、バイトに分かれた文字を除いて、そのまま使う
    const unused = ids.every((id) => this.noise.has(id)) ? this.special : this.noise;
    return ids.map((id) => ({
      id,
      text: show(this.data.pieces[id]),
      used: !unused.has(id),
    }));
  }

  async search(query: string, limit = 50): Promise<SearchResult> {
    const { data } = this;
    const text = query.normalize("NFKC").trim();
    const tokens = this.tokenize(text);
    const used = tokens.filter((token) => token.used).map((token) => token.id);
    if (used.length === 0) return { query, tokens, results: [] };

    const representative = await this.average(used);
    const scores = data.candidates.similarities(representative);

    // 入力そのものと、その活用形は結果に出さない
    const seen = new Set<string | null>([text.toLowerCase()]);
    for (const id of used) seen.add(data.labels[id]);

    const rows: number[] = [];
    const results: Match[] = [];
    for (const row of Uint32Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a])) {
      const id = this.ids[row];
      const word = data.labels[id]!;
      if (seen.has(word)) continue;
      seen.add(word);
      rows.push(row);
      results.push({
        rank: results.length + 1,
        word,
        token: show(data.pieces[id]),
        token_id: id,
        score: Math.min(1, scores[row] * data.scale),
        direction: null,
      });
      if (results.length === limit) break;
    }

    const placed = rows.slice(0, MAP_SIZE).map((row) => data.candidates.row(row));
    directions(placed, representative).forEach((direction, i) => {
      results[i].direction = direction;
    });
    return { query, tokens, results };
  }

  /** 入力のトークンのベクトルを平均した、長さ1の代表ベクトル。 */
  private async average(ids: number[]): Promise<Float32Array> {
    const vectors = await Promise.all(ids.map((id) => this.data.inputVector(id)));
    const sum = new Float32Array(vectors[0].length);
    vectors.forEach((vector, i) => {
      const norm = this.data.norms[ids[i]];
      for (let d = 0; d < sum.length; d++) sum[d] += vector[d] * norm;
    });
    return normalizeLength(sum);
  }
}
