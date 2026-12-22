import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

/** 一緒に配る部品と書体のライセンス文を、1つのファイルにまとめて出力する。 */
function licenses() {
  const sources = [
    ["デジタル庁デザインシステム コードスニペット(HTML版)", "src/dads/LICENSE"],
    ["Noto Sans JP", "node_modules/@fontsource-variable/noto-sans-jp/LICENSE"],
  ];
  return {
    name: "licenses",
    generateBundle() {
      const source = sources
        .map(([name, path]) => `${name}\n\n${readFileSync(new URL(path, import.meta.url), "utf8").trim()}\n`)
        .join(`\n${"-".repeat(72)}\n\n`);
      this.emitFile({ type: "asset", fileName: "licenses.txt", source });
    },
  };
}

export default defineConfig({
  // GitHub Pagesでは https://<名前>.github.io/<リポジトリ名>/ の下に置かれるので、相対パスにする
  base: "./",
  plugins: [licenses()],
});
