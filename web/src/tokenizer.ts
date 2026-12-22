/** SentencePiece(Unigram)の分割を、モデル付属のものと同じ規則で行う。 */
export class Tokenizer {
  private readonly ids = new Map<string, number>();
  private readonly byteIds: number[] = [];
  private readonly unknownScore: number;
  private readonly longest: number;

  constructor(
    pieces: string[],
    private readonly scores: Float32Array,
    special: number[],
  ) {
    const skip = new Set(special);
    let lowest = Infinity;
    let longest = 1;
    pieces.forEach((piece, id) => {
      if (!skip.has(id)) {
        this.ids.set(piece, id);
        lowest = Math.min(lowest, scores[id]);
        longest = Math.max(longest, piece.length);
        return;
      }
      const byte = /^<0x([0-9A-F]{2})>$/.exec(piece);
      if (byte) this.byteIds[parseInt(byte[1], 16)] = id;
    });
    this.unknownScore = lowest - 10;
    this.longest = longest;
  }

  /** スコアの合計が一番大きくなる分け方を選ぶ。語彙にない文字はバイトに分ける。 */
  encode(text: string): number[] {
    const input = text.replaceAll(" ", "▁");
    const n = input.length;
    // best[i]: 先頭から i 文字目までの一番良い分け方の、合計と最後のトークン
    const best = new Float32Array(n + 1);
    const from = new Int32Array(n + 1).fill(-1);
    const last = new Int32Array(n + 1);

    const offer = (start: number, end: number, id: number, score: number): void => {
      const total = Math.fround(best[start] + score);
      if (from[end] === -1 || total > best[end]) {
        best[end] = total;
        from[end] = start;
        last[end] = id;
      }
    };

    for (let start = 0; start < n; ) {
      const step = input.codePointAt(start)! > 0xffff ? 2 : 1;
      let single = false;
      for (let end = start + step; end <= Math.min(n, start + this.longest); end++) {
        const id = this.ids.get(input.slice(start, end));
        if (id === undefined) continue;
        offer(start, end, id, this.scores[id]);
        if (end === start + step) single = true;
      }
      if (!single) offer(start, start + step, -1, this.unknownScore);
      start += step;
    }

    const result: number[] = [];
    for (let end = n; end > 0; end = from[end]) {
      if (last[end] !== -1) {
        result.push(last[end]);
        continue;
      }
      const bytes = new TextEncoder().encode(input.slice(from[end], end));
      for (const byte of bytes.reverse()) result.push(this.byteIds[byte]);
    }
    return result.reverse();
  }
}
