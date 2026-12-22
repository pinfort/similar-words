import { expect, test } from "vitest";
import { Tokenizer } from "./tokenizer";

const BYTES = ["<0xE7>", "<0x8A>", "<0xAC>"];
const PIECES = ["<s>", ...BYTES, "▁", "a", "b", "ab", "abc", "c", "𠮷"];
const SCORES = Float32Array.from([0, 0, 0, 0, -3, -2, -2, -3, -9, -2, -4]);
const tokenizer = new Tokenizer(PIECES, SCORES, [0, 1, 2, 3]);
const split = (text: string) => tokenizer.encode(text).map((id) => PIECES[id]);

test("合計が一番大きい分け方を選ぶ", () => {
  expect(split("abc")).toEqual(["ab", "c"]);
  expect(split("")).toEqual([]);
});

test("空白は▁として扱う", () => {
  expect(split("a b")).toEqual(["a", "▁", "b"]);
});

test("語彙にない文字はUTF-8のバイトに分ける", () => {
  expect(split("a犬b")).toEqual(["a", ...BYTES, "b"]);
});

test("サロゲートペアの文字を途中で切らない", () => {
  expect(split("a𠮷b")).toEqual(["a", "𠮷", "b"]);
});

test("特殊トークンの表記を入力しても、特殊トークンにならない", () => {
  expect(tokenizer.encode("<s>")).not.toContain(0);
});
