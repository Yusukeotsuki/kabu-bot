"""J-Quants API（JPX公式、V2）から決算の数字を取得する。

- APIキーは環境変数 `JQUANTS_API_KEY` から読む。ファイル、ログ、例外の文面には出さない。
- 無料プランは1分あたり5回まで。間隔をあけて呼ぶ。
- 取得したデータそのものは、Git にもレポートにも入れない（J-Quants の規約で、データの配布は禁止されている）。
  保存先は `.gitignore` に入れた手元のフォルダだけ。

仕様：https://jpx-jquants.com/ja/spec/fin-summary
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

BASE = "https://api.jquants.com/v2"
KEY_ENV = "JQUANTS_API_KEY"


class JQuantsError(RuntimeError):
    pass


class Client:
    def __init__(self, api_key: str | None = None, per_minute: int = 5, session=None, sleep=time.sleep,
                 clock=time.monotonic):
        key = api_key or os.environ.get(KEY_ENV, "")
        if not key:
            raise JQuantsError(f"J-Quants のAPIキーがありません。環境変数 {KEY_ENV} に設定してください。")
        if session is None:
            import requests
            session = requests.Session()
        self._key, self._session, self._sleep, self._clock = key, session, sleep, clock
        self._gap = 60.0 / per_minute + 0.5
        self._last = None
        self.calls = 0

    def _wait(self) -> None:
        if self._last is not None:
            rest = self._gap - (self._clock() - self._last)
            if rest > 0:
                self._sleep(rest)
        self._last = self._clock()

    def get(self, path: str, **params) -> list[dict]:
        """ページを最後までたどって、data をまとめて返す。"""
        out, page = [], None
        for _ in range(200):
            query = {k: v for k, v in params.items() if v is not None}
            if page:
                query["pagination_key"] = page
            for attempt in range(4):
                self._wait()
                self.calls += 1
                resp = self._session.get(BASE + path, params=query, headers={"x-api-key": self._key}, timeout=60)
                if resp.status_code != 429:
                    break
                self._sleep(60 * (attempt + 1))                # 回数の上限に当たったら、待ってやり直す
            if resp.status_code != 200:
                # 応答の本文は出さない（鍵や取得データが混ざらないように、状態だけを伝える）
                raise JQuantsError(f"J-Quants の取得に失敗しました（{path}、HTTP {resp.status_code}）。")
            body = resp.json()
            out.extend(body.get("data") or [])
            page = body.get("pagination_key")
            if not page:
                return out
        raise JQuantsError(f"J-Quants の応答のページが多すぎます（{path}）。")

    def fin_summary(self, code: str) -> list[dict]:
        """決算短信などのサマリー（1銘柄ぶん。契約しているプランの期間内）。"""
        return self.get("/fins/summary", code=code)


def fetch_summaries(codes: list[str], cache_dir: str | Path, client: Client | None = None,
                    max_age_days: float = 6.0, per_minute: int = 5, progress=print) -> dict:
    """対象の銘柄の決算サマリーを取得して、手元のフォルダに保存する。新しい保存があれば取り直さない。"""
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    now, got, failed = time.time(), 0, []
    for i, code in enumerate(codes):
        path = d / f"summary_{code}.json"
        if path.exists() and now - path.stat().st_mtime < max_age_days * 86400:
            continue
        client = client or Client(per_minute=per_minute)      # 取得が必要になって初めて、鍵を読む
        try:
            rows = client.fin_summary(code)
        except JQuantsError as e:
            failed.append(code)
            if len(failed) >= 5 and got == 0:                  # 最初から続けて失敗するなら、鍵やプランの問題
                raise JQuantsError(f"{e} 最初の5銘柄がすべて失敗したので中止しました。") from None
            continue
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        got += 1
        if got % 20 == 0:
            progress(f"  決算サマリー：{i + 1} / {len(codes)} 銘柄まで取得")
    return {"fetched": got, "failed": failed}


def load_summaries(codes: list[str], cache_dir: str | Path) -> list[dict]:
    d, out = Path(cache_dir), []
    for code in codes:
        path = d / f"summary_{code}.json"
        if path.exists():
            out.extend(json.loads(path.read_text(encoding="utf-8")))
    return out
