/** テスト用に、整数の値(0以上 2^bits 未満)を1行ずつ PackedVectors の形に詰める。 */
export function pack(rows: number[][], bits: number): Uint8Array {
  const planeBytes = rows[0].length / 8;
  const data = new Uint8Array(rows.length * planeBytes * bits);
  rows.forEach((codes, row) => {
    codes.forEach((code, d) => {
      for (let plane = 0; plane < bits; plane++) {
        if ((code >> (bits - 1 - plane)) & 1) {
          data[(row * bits + plane) * planeBytes + (d >> 3)] |= 0x80 >> (d & 7);
        }
      }
    });
  });
  return data;
}
