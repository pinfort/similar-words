import { expect, test } from "vitest";
import { pack } from "./testing";
import { dot, normalizeLength, PackedVectors } from "./vectors";

const random = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

test.each([2, 3, 4])("%iビットの値を取り出し、類似度を計算する", (bits) => {
  const next = random(bits);
  const codes = Array.from({ length: 20 }, () =>
    Array.from({ length: 64 }, () => Math.floor(next() * 2 ** bits)),
  );
  const plain = codes.map((row) =>
    normalizeLength(Float32Array.from(row, (code) => code - (2 ** bits - 1) / 2)),
  );
  const vectors = new PackedVectors(pack(codes, bits), 64, bits);
  expect(vectors.rows).toBe(20);
  codes.forEach((_, i) => expect(dot(vectors.row(i), plain[i])).toBeCloseTo(1, 5));

  const query = normalizeLength(Float32Array.from({ length: 64 }, () => next() - 0.5));
  vectors.similarities(query).forEach((value, i) => {
    expect(value).toBeCloseTo(dot(plain[i], query), 5);
  });
});
