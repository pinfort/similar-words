import "@fontsource-variable/noto-sans-jp/index.css";
import "./dads/global.css";
import "./dads/button.css";
import "./dads/chip-label.css";
import "./dads/heading.css";
import "./dads/notification-banner.css";
import "./dads/progress-indicator.css";
import "./dads/search-box.css";
import "./dads/table.css";
import "./style.css";
import { loadSearchData } from "./data";
import { WordMap } from "./map";
import { SearchEngine } from "./search";
import type { Match, Token } from "./types";

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`#${id} がありません`);
  return found as T;
}

const form = element<HTMLFormElement>("form");
const input = element<HTMLInputElement>("query");
const inputError = element("input-error");
const status = element("status");
const notice = element("notice");
const failure = element<HTMLTemplateElement>("failure");
const loading = element("loading");
const percentage = element("percentage");
const output = element("output");
const tokenList = element("tokens");
const resultList = element("results");

const map = new WordMap(element("map"), document.querySelector<SVGSVGElement>("#canvas")!, {
  open: navigate,
  highlight,
});

/** 何回目の検索か。後から始めた検索があれば、前の結果は捨てる */
let latest = 0;
let engine: Promise<SearchEngine> | undefined;

/** 検索用データは大きいので、最初に検索するときまで読み込まない。 */
function getEngine(): Promise<SearchEngine> {
  if (!engine) {
    showProgress(0);
    loading.hidden = false;
    engine = loadSearchData(`${import.meta.env.BASE_URL}data/`, showProgress).then(
      (data) => new SearchEngine(data),
    );
    engine
      .catch(() => {
        engine = undefined; // 次の検索でやり直す
      })
      .finally(() => {
        loading.hidden = true;
      });
  }
  return engine;
}

function showProgress(ratio: number): void {
  const percent = Math.floor(ratio * 100);
  loading.style.setProperty("--value", String(percent));
  loading.setAttribute("aria-valuenow", String(percent));
  percentage.textContent = `${percent}%`;
}

function create(tag: string, className = "", text = ""): HTMLElement {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

function searchUrl(query: string): string {
  return `?${new URLSearchParams({ q: query })}`;
}

function tokenItem(token: Token): HTMLElement {
  const item = create("li");
  const chip = create("span", "dads-chip-label", token.text);
  chip.dataset.style = "outlined";
  chip.dataset.color = "gray";
  chip.title = `トークンID ${token.id}`;
  item.append(chip);
  if (!token.used) {
    chip.classList.add("unused");
    item.append(create("span", "unused-note", "意味を持たない断片のため、計算に使っていません"));
  }
  return item;
}

/** 一覧と地図で、同じ言葉を同時に目立たせる。 */
function highlight(rank: number | null): void {
  for (const row of resultList.querySelectorAll<HTMLElement>("tr")) {
    row.classList.toggle("active", row.dataset.rank === String(rank));
  }
  map.highlight(rank);
}

function resultRow(match: Match): HTMLElement {
  const row = create("tr");
  row.dataset.rank = String(match.rank);

  const link = create("a", "", match.word) as HTMLAnchorElement;
  link.href = searchUrl(match.word);
  link.title = `トークン: ${match.token}(ID ${match.token_id})`;
  link.addEventListener("click", (event) => {
    // 新しいタブで開く操作などは、ブラウザに任せる
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(match.word);
  });
  const word = create("td", "word");
  word.append(link);

  const bar = create("span", "bar");
  bar.style.setProperty("--score", String(Math.max(0, match.score)));
  bar.ariaHidden = "true";
  const score = create("td");
  const inner = create("div", "score");
  inner.append(create("span", "", match.score.toFixed(3)), bar);
  score.append(inner);

  row.append(create("td", "rank", String(match.rank)), word, score);
  row.addEventListener("mouseenter", () => highlight(match.rank));
  row.addEventListener("mouseleave", () => highlight(null));
  link.addEventListener("focus", () => highlight(match.rank));
  link.addEventListener("blur", () => highlight(null));
  return row;
}

function clear(message = ""): void {
  output.hidden = true;
  notice.replaceChildren();
  status.textContent = message;
}

function showInputError(message: string): void {
  inputError.textContent = message;
  if (message) input.setAttribute("aria-invalid", "true");
  else input.removeAttribute("aria-invalid");
}

async function search(query: string): Promise<void> {
  const turn = ++latest;
  showInputError("");
  if (!query) {
    clear();
    return;
  }
  notice.replaceChildren();
  status.textContent = "検索しています";
  try {
    const result = await (await getEngine()).search(query);
    if (turn !== latest) return;
    if (result.results.length === 0) {
      clear("関係する言葉が見つかりませんでした。別の言葉で検索してください。");
      return;
    }
    tokenList.replaceChildren(...result.tokens.map(tokenItem));
    resultList.replaceChildren(...result.results.map(resultRow));
    status.textContent = `「${result.query}」に関係する言葉 ${result.results.length}件`;
    output.hidden = false;
    map.show(result.query, result.results);
  } catch (error) {
    console.error(error);
    if (turn !== latest) return;
    clear();
    notice.replaceChildren(failure.content.cloneNode(true));
  }
}

/** URLに言葉を残し、戻るボタンで前の検索に戻れるようにする。 */
function navigate(query: string): void {
  history.pushState(null, "", searchUrl(query));
  openFromUrl();
  scrollTo({ top: 0 });
}

function openFromUrl(): void {
  const query = new URLSearchParams(location.search).get("q")?.trim() ?? "";
  input.value = query;
  document.title = query ? `${query} - 関連語スコア` : "関連語スコア";
  void search(query);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (query) {
    navigate(query);
  } else {
    showInputError("言葉を入力してください。");
    input.focus();
  }
});
addEventListener("popstate", openFromUrl);
openFromUrl();
