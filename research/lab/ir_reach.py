"""GitHub の自動実行から、会社のサイトの決算短信を読めるか（経路の確認。成績の検証ではない）

書いた人：Claude、2026-12-23

- 各サイトの robots.txt を先に読み、断っている場所は取らない。1回ごとに3秒あける。名乗りは kabu-bot-research。
- PDF もその本文も保存しない。表示するのは、届いたか、文字を取り出せたか、手元の表の数字がそのまま載っているか、だけ。
- 表の数字は `research/earnings/q3_guidance.csv`・`q3_replication.csv`（Codex が短信から写したもの）。元の短信との照合を兼ねる。

    tools/lab.sh research/lab/ir_reach.py
"""
import csv
import io
import re
import time
import unicodedata
from collections import Counter
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests

UA = "kabu-bot-research/1.0 (+https://github.com/Yusukeotsuki/kabu-bot)"
CALENDAR = "https://www.jpx.co.jp/listing/event-schedules/financial-announcement/index.html"
PAGES = {"ファナック": "https://www.fanuc.co.jp/ja/ir/announce/", "東京エレクトロン": "https://www.tel.co.jp/ir/library/report/index.html",
         "任天堂": "https://www.nintendo.co.jp/ir/index.html", "イオン": "https://www.aeon.info/ir/", "セブン&アイ": "https://www.7andi.com/ir/",
         "トヨタ": "https://global.toyota/jp/ir/", "ホンダ": "https://global.honda/jp/investors/", "日立": "https://www.hitachi.co.jp/IR/",
         "ソニーG": "https://www.sony.com/ja/SonyInfo/IR/", "三菱電機": "https://www.mitsubishielectric.co.jp/ja/investors/",
         "安川電機": "https://www.yaskawa.co.jp/ir", "ナブテスコ": "https://www.nabtesco.com/ir/"}
robots: dict = {}
last = 0.0
seen: Counter = Counter()


def get(url):
    """(状態, 応答)。robots.txt が断っていれば取らない。"""
    global last
    host = urlsplit(url).netloc
    try:
        if host not in robots:
            r = requests.get(f"https://{host}/robots.txt", headers={"User-Agent": UA}, timeout=20)
            rp = RobotFileParser()
            if r.status_code in (401, 403):
                rp.disallow_all = True
            elif r.status_code >= 400:
                rp.allow_all = True
            else:
                rp.parse(r.text.splitlines())
            robots[host] = rp
        if not robots[host].can_fetch(UA, url):
            return "robots.txt が断っている", None
        time.sleep(max(0.0, 3 - (time.monotonic() - last)))
        r = requests.get(url, headers={"User-Agent": UA}, timeout=40)
        last = time.monotonic()
        return (f"HTTP {r.status_code}", r if r.ok else None)
    except requests.RequestException as e:
        return type(e).__name__, None


def pdf_text(body, pages=6):
    """だれでもパスワードなしで開ける PDF だけを読む。文字の取り出しを禁じる設定なら、取り出さない。"""
    from pypdf import PdfReader
    from pypdf.constants import UserAccessPermissions as Allow
    r = PdfReader(io.BytesIO(body))
    if r.is_encrypted:
        seen["暗号化"] += 1
        if not r.decrypt(""):
            raise PermissionError("パスワードが要る")
        if not (r.user_access_permissions or Allow(0)) & Allow.EXTRACT:
            seen["取り出し禁止"] += 1
            raise PermissionError("文字の取り出しが禁止")
    text = unicodedata.normalize("NFKC", "".join((p.extract_text() or "") for p in r.pages[:pages]))
    seen["文字数が少ない"] += len(text) < 500
    return text


def main():
    state, r = get(CALENDAR)
    links = [] if r is None else sorted({urljoin(CALENDAR, h) for h in re.findall(r'href="([^"]+\.xlsx?)"', r.text)})
    print(f"## 決算発表の予定表（JPX）\n- ページ：{state}、Excel の数 {len(links)}")
    for u in links[:3]:
        s, x = get(u)
        note = ""
        if x is not None:
            try:
                import pandas as pd
                note = f"、{len(pd.read_excel(io.BytesIO(x.content), header=None))}行"
            except Exception as e:
                note = f"、読めない（{type(e).__name__}）"
        print(f"- {u.rsplit('/', 1)[-1]}：{s}{note}")

    print("\n## 会社の IR のページ\n| 会社 | 状態 | PDF へのリンク | そのうち、短信らしいもの |\n|---|---|---|---|")
    for name, u in PAGES.items():
        s, x = get(u)
        if x is None:
            print(f"| {name} | {s} | – | – |")
            continue
        x.encoding = x.apparent_encoding
        a = re.findall(r'<a[^>]+href="([^"]+\.pdf[^"]*)"[^>]*>(.*?)</a>', x.text, re.S | re.I)
        tan = [h for h, t in a if "短信" in re.sub("<[^>]+>", "", t) or "tanshin" in h.lower()]
        print(f"| {name} | {s} | {len(a)} | {len(tan)} |")

    print("\n## 短信の PDF と、手元の表の照合\n| 会社 | 決算期 | 第3四半期の短信 | 9か月の利益 | 会社予想 | 本決算の短信 | 通期の実績 |\n|---|---|---|---|---|---|---|")
    total, hit, reached = 0, 0, 0
    for f in ("q3_guidance", "q3_replication"):
        for row in csv.DictReader(open(f"research/earnings/{f}.csv", encoding="utf-8")):
            cells = []
            for url, keys in ((row["q3_url"], ("ytd", "company")), (row["fy_url"], ("actual",))):
                s, x = get(url)
                text = ""
                if x is not None:
                    try:
                        x_raw = pdf_text(x.content)
                        text = re.sub(r"\s+", "", x_raw)
                    except Exception as e:
                        s += f"、読めない（{e if isinstance(e, PermissionError) else type(e).__name__}）"
                reached += bool(text)
                if text and not any(f"{int(row[k]):,}" in text for k in keys):      # 見つからない理由を知るための手がかり（中身は出さない）
                    print(f"<!-- {row['code']} {row['march']} {keys}：{len(text)}字、数字 {len(re.findall('[0-9]', text))}個、営業利益の語 {'営業利益' in text}、"
                          f"空白を除かない形 {[f'{int(row[k]):,}' in x_raw for k in keys]} -->")
                cells.append(s if text or x is None else s + "、文字なし")
                for k in keys:
                    ok = f"{int(row[k]):,}" in text if text else None
                    total += ok is not None
                    hit += ok is True
                    cells.append("一致" if ok else "–" if ok is None else "**見つからない**")
            print(f"| {row['code']} | {row['march']} | {' | '.join(cells)} |")
    print(f"\nPDF の状態：{dict(seen)}")
    print(f"\n文字を取り出せた PDF：{reached}。照合できた数字 {total} のうち、短信にそのまま載っていたもの {hit}。")


if __name__ == "__main__":
    main()
