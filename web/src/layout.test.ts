import { expect, test } from "vitest";
import { circularOrder, directions } from "./layout";
import { normalizeLength } from "./vectors";

const unit = (...values: number[]) => normalizeLength(Float32Array.from(values));

// 入力語は z 方向。候補は「x に近い組」と「y に近い組」を交互に並べたもの
const CENTER = unit(0, 0, 1);
const GROUPS = [
  unit(1, 0, 1), unit(0, 1, 1), unit(1, 0.1, 2), unit(0.1, 1, 1), unit(1, 0.2, 1), unit(0.2, 1, 3),
];

function around() {
  const angles = directions(GROUPS, CENTER);
  const order = angles.map((_, i) => i).sort((a, b) => angles[a] - angles[b]);
  return order.map((from, i) => {
    const to = order[(i + 1) % order.length];
    return { gap: (angles[to] - angles[from] + 1) % 1, border: from % 2 !== to % 2 };
  });
}

test("似た候補が隣り合う", () => {
  expect(around().filter((step) => step.border)).toHaveLength(2);
});

test("組の境目は、組の中より広く空く", () => {
  const gaps = (border: boolean) => around().filter((s) => s.border === border).map((s) => s.gap);
  expect(Math.min(...gaps(true))).toBeGreaterThan(Math.max(...gaps(false)));
});

test("方向は一周に収まり、重ならない", () => {
  for (const n of [0, 1, 2, 3, 4, 40]) {
    const vectors = Array.from({ length: n }, (_, i) =>
      unit(...Array.from({ length: 8 }, (_, d) => Math.sin(i * 7.3 + d * d * 1.7))),
    );
    const angles = directions(vectors, unit(1, 1, 1, 1, 1, 1, 1, 1));
    expect(new Set(angles).size).toBe(n);
    expect(angles.every((angle) => angle >= 0 && angle < 1)).toBe(true);
  }
});

test("順番には全員が1回ずつ入る", () => {
  const s = Array.from({ length: 12 }, (_, i) =>
    Array.from({ length: 12 }, (_, j) => Math.sin(i * j + i + j)),
  );
  expect(circularOrder(s).sort((a, b) => a - b)).toEqual(s.map((_, i) => i));
});
