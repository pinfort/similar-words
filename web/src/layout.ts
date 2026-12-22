/**
 * 二次元の地図で、各候補を中心から見てどの方向に置くかを決める。
 *
 * 距離はスコアで決まるので、ここで選べるのは方向だけ。
 * 互いに似た候補が隣り合うように円周上の順番を決め、似ていない境目は広く空ける。
 */
import { dot, normalizeLength } from "./vectors";

/** 隣同士がまったく似ていないとき、よく似たときの何倍広く空けるか */
const WIDEST_GAP = 4;

/** 隣同士の類似度の合計が大きくなる、円周上の順番を返す。 */
export function circularOrder(similarity: number[][]): number[] {
  const n = similarity.length;
  if (n <= 3) return similarity.map((_, i) => i);

  // 似ている組から順に鎖をつなぎ、最後に1本の順番にする
  const chains = similarity.map((_, i) => [i]);
  const between = (left: number[], right: number[]): number => {
    let sum = 0;
    for (const a of left) for (const b of right) sum += similarity[a][b];
    return sum / (left.length * right.length);
  };
  while (chains.length > 1) {
    let best = -Infinity;
    let pair = [0, 1];
    for (let a = 0; a < chains.length; a++) {
      for (let b = a + 1; b < chains.length; b++) {
        const score = between(chains[a], chains[b]);
        if (score > best) {
          best = score;
          pair = [a, b];
        }
      }
    }
    const [a, b] = pair;
    const [right] = chains.splice(b, 1);
    chains[a] = joinClosest(chains[a], right, similarity);
  }
  return untangle(chains[0], similarity);
}

/** つなぎ目が一番似るように、それぞれの向きを選んでつなぐ。 */
function joinClosest(left: number[], right: number[], similarity: number[][]): number[] {
  let best = -Infinity;
  let joined: number[] = [];
  for (const x of [left, left.toReversed()]) {
    for (const y of [right, right.toReversed()]) {
      const score = similarity[x[x.length - 1]][y[0]];
      if (score > best) {
        best = score;
        joined = [...x, ...y];
      }
    }
  }
  return joined;
}

/** 区間を裏返すと良くなる場所がなくなるまで直す(2-opt法)。 */
function untangle(order: number[], s: number[][]): number[] {
  const n = order.length;
  let improved = true;
  while (improved) {
    improved = false;
    for (let i = 0; i < n - 1; i++) {
      for (let j = i + 2; j < (i ? n : n - 1); j++) {
        const [a, b, c, d] = [order[i], order[i + 1], order[j], order[(j + 1) % n]];
        if (s[a][c] + s[b][d] > s[a][b] + s[c][d] + 1e-6) {
          order.splice(i + 1, j - i, ...order.slice(i + 1, j + 1).reverse());
          improved = true;
        }
      }
    }
  }
  return order;
}

/**
 * 各候補の方向を、真上を0とした時計回りの角度(0以上1未満、1で一周)で返す。
 * vectors と center は長さ1のベクトル。
 */
export function directions(vectors: Float32Array[], center: Float32Array): number[] {
  const n = vectors.length;
  if (n === 0) return [];
  // 入力語に似ている分は全候補に共通なので、除いてから互いを比べる
  const rest = vectors.map((vector) => {
    const common = dot(vector, center);
    return normalizeLength(vector.map((value, i) => value - common * center[i]));
  });
  const similarity = rest.map((a) => rest.map((b) => dot(a, b)));

  let order = circularOrder(similarity);
  let gaps = order.map((from, i) => {
    const near = similarity[from][order[(i + 1) % n]];
    // 類似度0.4以上は最小の間隔、0以下は最大の間隔にする
    return 1 + (WIDEST_GAP - 1) * Math.min(1, Math.max(0, 1 - near / 0.4));
  });

  // 一番大きな境目が真上に来るように始点を選ぶ
  const start = (gaps.indexOf(Math.max(...gaps)) + 1) % n;
  order = [...order.slice(start), ...order.slice(0, start)];
  gaps = [...gaps.slice(start), ...gaps.slice(0, start)];
  const total = gaps.reduce((sum, gap) => sum + gap, 0);

  const result = new Array<number>(n);
  let position = gaps[n - 1] / 2;
  order.forEach((index, i) => {
    result[index] = position / total;
    position += gaps[i];
  });
  return result;
}
