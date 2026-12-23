"""急落リバウンドの口座を main に入れる前の、実際の株価での予行（2026-12-23）。成績は計算しない。

    tools/lab.sh research/verification/rebound_account_check.py

リポジトリを一時の場所に写し、そこで毎日の実行（python -m kabu paper）を動かす。元の state や signals には触れない。確かめること：
(1) 最後まで動く、(2) 新しい口座が300万円で始まる、(3) ほかの口座の状態が変わらない（新しい営業日がなければ）、(4) 候補の一覧が、検証のコードと一致する。
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from kabu import data, rebound
from kabu.runner import load_config, settled_cutoff
from research.verification import rebound as study


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        shutil.copytree(".", root, ignore=shutil.ignore_patterns("data_cache*", "__pycache__", "lab_charts"))
        r = subprocess.run([sys.executable, "-m", "kabu", "paper"], cwd=root, capture_output=True, text=True)
        print(r.stdout[-3500:], r.stderr[-2500:])
        if r.returncode:
            sys.exit("毎日の実行が失敗した")
        for p in sorted((root / "state").glob("*.json")):
            now, old = json.loads(p.read_text()), Path("state") / p.name
            was = json.loads(old.read_text()) if old.exists() else None
            print(p.stem, now["last_date"], now["history"][-1], "新しい口座" if was is None else "変わらない" if now == was else f"変わった（前は {was['last_date']} まで）")
        for p in (root / "signals_rebound").glob("*.json"):
            print(p.name, p.read_text())
        print((root / "reports" / "decisions_rebound.md").read_text())
        cfg = load_config()
        cache = root / cfg["data"]["cache_dir"]
        opens, closes, _ = data.load_cache(cache)
        opens, closes, _ = data.quality_filter(opens, closes, max_ratio=cfg["data"].get("max_daily_ratio", 1.6))
        index = data.load_index(cache)
        cut = settled_cutoff()
        closes = closes[closes.index <= cut]
    uni = [c for c in data.load_universe(cfg["data"]["universe_file"])["code"] if c in closes.columns and c != cfg["data"]["benchmark"]]
    found = rebound.find(closes, index, uni)
    M, C = index.reindex(closes.index).to_numpy(float), closes[uni].to_numpy(float)
    ref = {(closes.index[i].strftime("%Y-%m-%d"), uni[j], c) for i, j, c in study.events(C, C, M, rebound.DEPTH) if C[i, j] <= C[i - study.PRE, j] * (1 - study.ROOM)}
    mine = {(d, r["code"], r["cause"]) for d, rows in found.items() for r in rows}
    print(f"候補の一致：検証のコード {len(ref)} 件、口座のコード {len(mine)} 件、食い違い {len(ref ^ mine)} 件。日経平均の最後の日 {index.dropna().index[-1].date()}、株価の最後の日 {closes.index[-1].date()}")
    by = pd.Series([d[:4] for d, _, c in mine if c == "ext"]).value_counts().sort_index()
    print("外の原因の候補（年ごとの件数）：", by.to_dict(), "　最近の10件：", sorted(x for x in mine if x[2] == "ext")[-10:])


if __name__ == "__main__":
    main()
