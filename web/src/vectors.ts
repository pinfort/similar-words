/**
 * 1次元あたり数ビットに丸めたベクトルの集まり。
 * 1行は「上位の桁の全次元、次の桁の全次元、…」の順に並ぶ。作る側は src/similar_words/quantize.py。
 */
export class PackedVectors {
  readonly rows: number;
  private readonly planeBytes: number;
  private readonly rowBytes: number;
  private lengths: Float32Array | undefined;

  constructor(
    private readonly data: Uint8Array,
    readonly dimensions: number,
    private readonly bits: number,
  ) {
    this.planeBytes = dimensions / 8;
    this.rowBytes = this.planeBytes * bits;
    this.rows = data.length / this.rowBytes;
  }

  /** 丸めた値を、長さ1に直したベクトルとして取り出す。 */
  row(index: number): Float32Array {
    const values = new Float32Array(this.dimensions);
    const start = index * this.rowBytes;
    const middle = (2 ** this.bits - 1) / 2;
    for (let d = 0; d < this.dimensions; d++) {
      let code = 0;
      for (let plane = 0; plane < this.bits; plane++) {
        const byte = this.data[start + plane * this.planeBytes + (d >> 3)];
        code = code * 2 + ((byte >> (7 - (d & 7))) & 1);
      }
      values[d] = code - middle;
    }
    return normalizeLength(values);
  }

  /** 全部の行と、長さ1のベクトルとのコサイン類似度。 */
  similarities(vector: Float32Array): Float32Array {
    const { planeBytes, rowBytes, bits, data, rows } = this;
    // 8次元分のビットの組み合わせごとに、内積への寄与を先に計算しておく
    const table = new Float32Array(planeBytes * 256);
    let sum = 0;
    for (let k = 0; k < planeBytes; k++) {
      for (let bit = 0; bit < 8; bit++) {
        const value = vector[k * 8 + bit];
        const mask = 1 << (7 - bit);
        sum += value;
        for (let byte = 0; byte < 256; byte++) if (byte & mask) table[k * 256 + byte] += value;
      }
    }
    const offset = (sum * (2 ** bits - 1)) / 2;
    const lengths = (this.lengths ??= this.measure());

    const result = new Float32Array(rows);
    for (let row = 0; row < rows; row++) {
      let total = 0;
      let at = row * rowBytes;
      for (let plane = 0; plane < bits; plane++) {
        let part = 0;
        for (let k = 0; k < planeBytes; k++) part += table[(k << 8) | data[at++]];
        total = total * 2 + part;
      }
      result[row] = (total - offset) / lengths[row];
    }
    return result;
  }

  /** 丸めた値のままの長さを、桁どうしの重なりを数えて求める。 */
  private measure(): Float32Array {
    const { planeBytes, rowBytes, bits, data, rows, dimensions } = this;
    const count = new Uint8Array(256);
    for (let byte = 1; byte < 256; byte++) count[byte] = count[byte >> 1] + (byte & 1);

    const middle = (2 ** bits - 1) / 2;
    const lengths = new Float32Array(rows);
    for (let row = 0; row < rows; row++) {
      const start = row * rowBytes;
      let squares = 0;
      let sum = 0;
      for (let a = 0; a < bits; a++) {
        for (let b = a; b < bits; b++) {
          let shared = 0;
          for (let k = 0; k < planeBytes; k++) {
            shared += count[data[start + a * planeBytes + k] & data[start + b * planeBytes + k]];
          }
          squares += shared * 2 ** (2 * bits - 2 - a - b) * (a === b ? 1 : 2);
          if (a === b) sum += shared * 2 ** (bits - 1 - a);
        }
      }
      lengths[row] = Math.sqrt(squares - 2 * middle * sum + dimensions * middle * middle);
    }
    return lengths;
  }
}

export function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function normalizeLength(vector: Float32Array): Float32Array {
  const length = Math.max(Math.sqrt(dot(vector, vector)), 1e-9);
  return vector.map((value) => value / length);
}
