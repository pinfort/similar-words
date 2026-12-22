import { expect, test } from "vitest";
import { SearchEngine, type SearchData } from "./search";
import { pack } from "./testing";
import { dot, normalizeLength, PackedVectors } from "./vectors";

const PIECES = ["<s>", "犬", "猫", "走る", "走って", "ー", "犬の", "山", "▁", "<0xE9>", "<0xB3>", "<0xA5>"];
const LABELS = [null, "犬", "猫", "走る", "走る", null, "犬", "山", null, null, null, null];
const CODES = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [3, 2, 1, 2, 1, 2, 1, 2],
  [3, 3, 1, 2, 1, 2, 2, 1],
  [1, 3, 3, 2, 0, 2, 1, 2],
  [2, 3, 3, 2, 0, 2, 1, 1],
  [0, 3, 0, 3, 0, 3, 0, 3],
  [3, 2, 1, 2, 1, 1, 1, 2],
  [0, 0, 1, 1, 3, 3, 2, 1],
  [3, 0, 3, 0, 3, 0, 3, 0],
  [3, 3, 3, 0, 0, 0, 0, 0],
  [3, 3, 3, 0, 0, 0, 0, 0],
  [3, 3, 3, 0, 0, 0, 0, 0],
];
const all = new PackedVectors(pack(CODES, 2), 8, 2);
const norms = Float32Array.from(PIECES, (_, i) => 1 + (i % 3));

function engine(changes: Partial<SearchData> = {}): SearchEngine {
  return new SearchEngine({
    pieces: PIECES,
    labels: LABELS,
    special: [0, 9, 10, 11],
    noise: [0, 5, 8, 9, 10, 11],
    scores: Float32Array.from(PIECES, (piece) => -piece.length),
    norms,
    candidates: new PackedVectors(pack(CODES.filter((_, i) => LABELS[i]), 2), 8, 2),
    scale: 1,
    inputVector: async (id) => all.row(id),
    ...changes,
  });
}

test("スコアは、入力トークンの平均とのコサイン類似度", async () => {
  const { results } = await engine().search("犬 走る");
  const [dog, run] = [all.row(1), all.row(3)];
  const mean = normalizeLength(dog.map((v, d) => (v * norms[1] + run[d] * norms[3]) / 2));
  expect(results.map((match) => match.word).sort()).toEqual(["山", "猫"]);
  for (const match of results) {
    expect(match.score).toBeCloseTo(dot(all.row(match.token_id), mean), 5);
  }
});

test("活用形はまとめ、一番高いスコアを残す", async () => {
  const { results } = await engine().search("猫");
  const runs = results.filter((match) => match.word === "走る");
  expect(runs).toHaveLength(1);
  const cos = (id: number) => dot(all.row(id), all.row(2));
  expect(runs[0].score).toBeCloseTo(Math.max(cos(3), cos(4)), 5);
  expect(results.map((match) => match.rank)).toEqual(results.map((_, i) => i + 1));
  const scores = results.map((match) => match.score);
  expect(scores).toEqual(scores.toSorted((a, b) => b - a));
});

test("入力自身と、候補でないトークンは出ない", async () => {
  const { results } = await engine().search("犬");
  expect(results.map((match) => match.word).sort()).toEqual(["山", "猫", "走る"]);
});

test("意味のない断片は、結果に影響しない", async () => {
  const { tokens, results } = await engine().search("犬ー");
  expect(tokens.map((token) => token.used)).toEqual([true, false]);
  expect(results).toEqual((await engine().search("犬")).results);
});

test("断片だけの入力でも検索できる", async () => {
  const { tokens, results } = await engine().search("ー");
  expect(tokens[0].used).toBe(true);
  expect(results).not.toHaveLength(0);
});

test("語彙にない文字だけの入力は、結果なしにする", async () => {
  const { tokens, results } = await engine().search("鳥");
  expect(tokens.every((token) => !token.used)).toBe(true);
  expect(results).toEqual([]);
});

test("件数の上限と、丸めの補正の倍率が効く", async () => {
  const [plain] = (await engine().search("山", 1)).results;
  const { results } = await engine({ scale: 1.1 }).search("山", 1);
  expect(results).toHaveLength(1);
  expect(results[0].score).toBeCloseTo(plain.score * 1.1, 5);
});
