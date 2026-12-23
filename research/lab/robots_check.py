"""置き場の一覧で「robots.txt が断っている」になった会社が、本当に断っているのかを分けて数える。ページは取らない。"""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import requests
from protego import Protego

UA = "kabu-bot-research/1.0 (+https://github.com/Yusukeotsuki/kabu-bot)"
B = Path("research/earnings/sources")
seeds = {r["code"]: r["url"] for r in csv.DictReader(open(B / "seeds.csv", encoding="utf-8"))}
rows = [r for r in json.loads((B / "tanshin.json").read_text(encoding="utf-8"))["companies"] if r["status"] != "確認済み"]


def one(r):
    u = seeds[r["code"]]
    host = urlsplit(u).netloc
    try:
        q = requests.get(f"https://{host}/robots.txt", headers={"User-Agent": UA}, timeout=20)
    except requests.RequestException as e:
        return r, f"つながらない（{type(e).__name__}）", ""
    if q.status_code != 200:
        return r, f"robots.txt が {q.status_code}", ""
    ok = Protego.parse(q.text).can_fetch(u, UA)
    lines = [x.strip() for x in q.text.splitlines() if x.strip() and not x.startswith("#")]
    return r, "許可" if ok else "明示で断り", "" if ok else " | ".join(lines[:6])[:160]


with ThreadPoolExecutor(8) as ex:
    for r, s, t in ex.map(one, rows):
        print(r["code"], r["name"], "｜", r["status"], "｜", s, "｜", t)
