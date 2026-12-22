"""検索APIと画面の配信。"""

import argparse
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from .engine import SearchEngine
from .prepare import DEFAULT_DIR

WEB_DIR = Path(__file__).resolve().parents[2] / "web" / "dist"


def create_app(engine: SearchEngine | None = None, web_dir: Path = WEB_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or SearchEngine.load(
            Path(os.environ.get("SIMILAR_WORDS_DATA", DEFAULT_DIR))
        )
        yield

    app = FastAPI(title="similar-words", lifespan=lifespan)

    @app.get("/api/similar")
    def similar(
        q: Annotated[str, Query(max_length=100)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict:
        if not q.strip():
            raise HTTPException(422, "言葉を入力してください。")
        tokens, matches = app.state.engine.search(q, limit)
        return {
            "query": q.strip(),
            "tokens": [asdict(token) for token in tokens],
            "results": [asdict(match) for match in matches],
        }

    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="関連語の検索画面を起動します。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data", type=Path, default=DEFAULT_DIR, help="検索用ファイルの場所")
    args = parser.parse_args()
    if not (args.data / "embedding.npy").is_file():
        parser.error("検索用ファイルがありません。先に similar-words-prepare を実行してください。")
    if not WEB_DIR.is_dir():
        print("画面が未作成です。web フォルダで npm install と npm run build を実行してください。")
    os.environ["SIMILAR_WORDS_DATA"] = str(args.data)
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
