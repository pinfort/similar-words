import type { Match } from "./types";

interface Actions {
  open: (word: string) => void;
  highlight: (rank: number | null) => void;
}

interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

const FONT = 14;
const CENTER_FONT = 18;
const DOT = 3.5;
/** 一番スコアの高い言葉を置く位置。中心の入力語と重なるときは、さらに外へ広げる。 */
const INNER = 0.24;

function svg(tag: string, attributes: Record<string, string | number>, text = ""): SVGElement {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  node.textContent = text;
  return node;
}

function overlap(a: Box, b: Box): number {
  const width = Math.min(a.right, b.right) - Math.max(a.left, b.left);
  const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
  return width > 0 && height > 0 ? width * height : 0;
}

/** 中心が入力語、距離がスコア、方向が候補どうしの近さを表す地図。 */
export class WordMap {
  private query = "";
  private matches: Match[] = [];
  private width = 0;
  private readonly ruler = document.createElement("canvas").getContext("2d")!;

  constructor(
    frame: HTMLElement,
    private readonly canvas: SVGSVGElement,
    private readonly actions: Actions,
  ) {
    new ResizeObserver(([entry]) => {
      const width = Math.floor(entry.contentRect.width);
      if (width === this.width) return;
      this.width = width;
      this.draw();
    }).observe(frame);
    // 文字の幅で配置を決めるので、フォントが届いたら測り直す
    document.fonts.addEventListener("loadingdone", () => this.draw());
  }

  show(query: string, matches: Match[]): void {
    this.query = query;
    this.matches = matches;
    this.draw();
  }

  highlight(rank: number | null): void {
    for (const node of this.canvas.querySelectorAll<SVGElement>(".node")) {
      const active = node.dataset.rank === String(rank);
      node.classList.toggle("active", active);
    }
  }

  private textWidth(text: string, size: number, weight = 400): number {
    this.ruler.font = `${weight} ${size}px ${getComputedStyle(this.canvas).fontFamily}`;
    return this.ruler.measureText(text).width;
  }

  private draw(): void {
    const width = this.width;
    // 狭い画面では、読める大きさのまま上位だけを置く
    const shown = this.matches
      .filter((match) => match.direction !== null)
      .slice(0, width < 340 ? 12 : width < 520 ? 20 : 40);
    if (width === 0 || shown.length === 0) {
      this.canvas.replaceChildren();
      return;
    }

    const side = width < 520 ? 48 : 72;
    const radius = Math.min(width / 2 - side, 300);
    const height = 2 * radius + 48;
    const cx = width / 2;
    const cy = height / 2;
    const queryWidth = Math.min(this.textWidth(this.query, CENTER_FONT, 700), 0.8 * radius);
    const inner = Math.max(INNER, (queryWidth / 2 + 12) / radius);
    const best = shown[0].score;
    const worst = shown[shown.length - 1].score;
    const distance = (score: number): number =>
      radius * (best > worst ? 1 - ((1 - inner) * (score - worst)) / (best - worst) : 1);

    this.canvas.setAttribute("viewBox", `0 0 ${width} ${height}`);
    this.canvas.style.height = `${height}px`;
    const bounds: Box = { left: 0, top: 0, right: width, bottom: height };

    const points = shown.map((match) => {
      const angle = match.direction! * 2 * Math.PI;
      const r = distance(match.score);
      return { match, x: cx + r * Math.sin(angle), y: cy - r * Math.cos(angle) };
    });

    const taken: Box[] = [
      { left: cx - queryWidth / 2, right: cx + queryWidth / 2, top: cy - 11, bottom: cy + 11 },
      ...points.map(({ x, y }) => ({
        left: x - DOT, right: x + DOT, top: y - DOT, bottom: y + DOT,
      })),
    ];

    const nodes = points.map(({ match, x, y }) => {
      const label = this.placeLabel(match.word, x, y, x >= cx, taken, bounds);
      taken.push(label.box);
      const node = svg("g", { class: "node", "data-rank": match.rank });
      node.append(svg("title", {}, `${match.word} ${match.score.toFixed(3)}`));
      if (label.far) {
        const left = Math.max(label.box.left, Math.min(x, label.box.right));
        const top = Math.max(label.box.top, Math.min(y, label.box.bottom));
        node.append(svg("line", { x1: x, y1: y, x2: left, y2: top }));
      }
      node.append(
        svg("circle", { cx: x, cy: y, r: DOT }),
        svg("text", { x: label.box.left, y: label.box.bottom - 4 }, match.word),
      );
      node.addEventListener("click", () => this.actions.open(match.word));
      node.addEventListener("mouseenter", () => this.actions.highlight(match.rank));
      node.addEventListener("mouseleave", () => this.actions.highlight(null));
      return node;
    });

    const center = svg("text", { class: "center", x: cx, y: cy + 6, "text-anchor": "middle" }, this.query);
    if (this.textWidth(this.query, CENTER_FONT, 700) > queryWidth) {
      center.setAttribute("textLength", String(queryWidth));
      center.setAttribute("lengthAdjust", "spacingAndGlyphs");
    }
    this.canvas.replaceChildren(...this.rings(cx, cy, best, worst, distance), center, ...nodes);
  }

  /** スコアの目盛りになる同心円。 */
  private rings(
    cx: number,
    cy: number,
    best: number,
    worst: number,
    distance: (score: number) => number,
  ): SVGElement[] {
    // 目盛りの数字どうしが重ならない、一番細かい刻みにする
    const step =
      [0.02, 0.05, 0.1, 0.2].find((value) => distance(worst) - distance(worst + value) >= 28) ?? 0.2;
    const rings: SVGElement[] = [];
    for (let i = Math.ceil(worst / step); i * step <= best; i++) {
      const r = distance(i * step);
      rings.push(
        svg("circle", { class: "ring", cx, cy, r }),
        svg("text", { class: "ring-label", x: cx, y: cy - r + 5, "text-anchor": "middle" }, (i * step).toFixed(2)),
      );
    }
    return rings;
  }

  /** 点の近くで、ほかの文字や点と一番重ならない場所を選ぶ。 */
  private placeLabel(
    word: string,
    x: number,
    y: number,
    preferRight: boolean,
    taken: Box[],
    bounds: Box,
  ): { box: Box; far: boolean } {
    const w = this.textWidth(word, FONT);
    const h = FONT + 4;
    let best: { box: Box; far: boolean; cost: number } | undefined;
    for (const gap of [DOT + 3, 14, 24, 36]) {
      const right = { left: x + gap, top: y - h / 2 };
      const left = { left: x - gap - w, top: y - h / 2 };
      const spots = [
        ...(preferRight ? [right, left] : [left, right]),
        { left: x - w / 2, top: y - gap - h },
        { left: x - w / 2, top: y + gap },
        { left: x + gap * 0.7, top: y - gap * 0.7 - h },
        { left: x + gap * 0.7, top: y + gap * 0.7 },
        { left: x - gap * 0.7 - w, top: y - gap * 0.7 - h },
        { left: x - gap * 0.7 - w, top: y + gap * 0.7 },
      ];
      for (const spot of spots) {
        const box = { ...spot, right: spot.left + w, bottom: spot.top + h };
        const outside = w * h - overlap(box, bounds);
        const cost = 3 * outside + taken.reduce((sum, other) => sum + overlap(box, other), 0);
        if (!best || cost < best.cost - 0.5) best = { box, far: gap > 10, cost };
        if (cost < 0.5) return best;
      }
    }
    return best!;
  }
}
