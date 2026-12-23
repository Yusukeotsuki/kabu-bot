"""会社ごとの「決算短信の置き場」の一覧を作る（経路の準備。成績の検証ではない）

書いた人：Claude、2026-12-23

- 出発点は `research/earnings/sources/seeds.csv`（会社の IR のページ。Claude が知識から書いた推測を含む）。
- 出発点からリンクを最大3段たどり、「短信」と書かれた PDF を探す。いちばん新しい1本を開き、
  **PDF の中の証券コードと「決算短信」の語**で、その会社のものかを確かめる。確かめられないものは「未確認」にする。
- robots.txt を先に読み、断っている場所は取らない。同じサイトには3秒以上（指定があればその秒数）あける。1社あたり22回まで。
- 一覧をブラウザの中で後から描くサイトは、2回目に実際のブラウザ（Chrome）で開いて読む。名乗り（UA）は同じで、断られたら読まない。
- PDF も本文も保存しない。残すのは、置き場の URL、最新の短信の URL、決算期、確認の結果だけ。

    tools/lab.sh research/lab/tanshin_sources.py            全社
    tools/lab.sh research/lab/tanshin_sources.py -- 未確認    前回、確かめられなかった会社だけ
"""
import csv
import io
import json
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit

import requests

UA = "kabu-bot-research/1.0 (+https://github.com/Yusukeotsuki/kabu-bot)"
BASE = Path("research/earnings/sources")
OUT = BASE / "tanshin.json"
MAX_REQ, MAX_DEPTH, SECONDS = 22, 3, 170
WORDS = ((r"短信|決算要旨|tanshin", 9), (r"決算(資料|情報|発表|関連|・)|業績・財務|financial[-_ ]?results|kessan|/results", 6),
         (r"IR ?ライブラリ|IR ?資料|資料(室|一覧)|開示|library|document", 5), (r"決算|業績|財務|earnings", 4), (r"投資家|株主|/ir\b|investor", 3))
SKIP = re.compile(r"/en[/_-]|/en$|english|recruit/|/news/20[01]|\.(zip|xlsx?|csv|jpe?g|png|mp4|mp3|pptx?|docx?|xml|ics)(\?|$)|mailto:|javascript:|tel:", re.I)
lock, hosts = threading.Lock(), {}


def norm(s):
    return unicodedata.normalize("NFKC", s or "")


class Host:
    """サイトごとに1つ。robots.txt と、間隔を守る。"""

    def __init__(self, name):
        self.lock, self.last, self.rules, self.gap, self.name, self.why = threading.Lock(), 0.0, None, 3.0, name, ""

    def get(self, url):
        from protego import Protego
        with self.lock:
            if self.rules is None:
                text = "User-agent: *\nDisallow: /"                        # 読めないときは、取らない側に倒す
                for _ in range(2):
                    try:
                        r = requests.get(f"https://{self.name}/robots.txt", headers={"User-Agent": UA}, timeout=30)
                    except requests.RequestException as e:
                        self.why = f"つながらない（{type(e).__name__}）"
                        time.sleep(5)
                        continue
                    self.why = "robots.txt が断っている"
                    if r.status_code in (401, 403, 429) or r.status_code >= 500:
                        self.why = f"サイトが自動アクセスを受け付けない（{r.status_code}）"
                    else:
                        text = "" if r.status_code >= 400 else r.text
                    break
                self.rules = Protego.parse(text)
                self.gap = max(3.0, min(float(self.rules.crawl_delay(UA) or 0), 30.0))
                self.last = time.monotonic()
            if not self.rules.can_fetch(url, UA):
                return self.why, None
            time.sleep(max(0.0, self.gap - (time.monotonic() - self.last)))
            try:
                r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "ja"}, timeout=30)
                state = str(r.status_code)
            except requests.RequestException as e:
                r, state = None, type(e).__name__
            self.last = time.monotonic()
        return state, (r if r is not None and r.ok else None)


def fetch(url):
    name = urlsplit(url).netloc
    with lock:
        h = hosts.setdefault(name, Host(name))
    return h.get(url)


def links(html, url):
    """(リンク先, 文字, まわりの文字)。"""
    from bs4 import BeautifulSoup
    soup, out = BeautifulSoup(html, "html.parser"), []
    for a in soup.find_all("a", href=True):
        href = urldefrag(urljoin(url, a["href"].strip()))[0].replace("http://", "https://", 1)
        if not href.startswith("https://") or SKIP.search(href):
            continue
        text = norm(" ".join([a.get_text(" ", strip=True), a.get("title", ""), a.get("aria-label", "")] + [i.get("alt", "") for i in a.find_all("img")]))
        near = a.find_parent(["tr", "li", "dl", "dd"])
        head = a.find_previous(["h2", "h3", "h4", "h5", "th", "dt", "caption"])
        around = norm((near.get_text(" ", strip=True)[:200] if near else "") + " / " + (head.get_text(" ", strip=True)[:80] if head else ""))
        out.append((href, text, around))
    return out


def root_of(u):
    parts = urlsplit(u).hostname.split(".")
    return ".".join(parts[-3:] if parts[-2] in ("co", "or", "ne") else parts[-2:])


def is_pdf(u, text=""):
    """アドレスに .pdf が無くても、「短信」と書かれたダウンロード用のリンクは PDF とみなす（開いて確かめる）。"""
    return ".pdf" in u.lower() or bool("短信" in text and re.search(r"/(download_file|download|document)/", u))


def pdf_score(u, text, around):
    if re.search(r"説明|補足|訂正|プレゼン|資料集|英文|English|データ|Q&A|質疑", text) and "短信" not in text:
        return 0
    return 3 if re.search(r"短信|決算要旨|tanshin", text + " " + u, re.I) else 2 if "短信" in around.split(" / ")[0] else 1 if "短信" in around else 0


def page_score(u, text):
    t = text + " " + u
    return max((s for p, s in WORDS if re.search(p, t, re.I)), default=0)


def read_pdf(body, code):
    """短信の1枚目から、証券コード・決算期・区分を読む。"""
    from pypdf import PdfReader
    from pypdf.constants import UserAccessPermissions as Allow
    r = PdfReader(io.BytesIO(body))
    if r.is_encrypted and (not r.decrypt("") or not (r.user_access_permissions or Allow(0)) & Allow.EXTRACT):
        return {"note": "取り出し禁止かパスワードつき"}
    t = re.sub(r"\s+", "", norm("".join((p.extract_text() or "") for p in r.pages[:3])))
    if len(re.findall(r"\d", t)) < 60:
        return {"note": "文字を取り出せない PDF"}
    q = r"(?:第([1-4])四半期(?:\(中間期\))?|(\(?中間期\)?|中間決算))?"
    fy = re.search(rf"(20\d\d|令和\d+)年(\d{{1,2}})月期{q}(?:\(中間期\)|\(累計\))?決算短信", t) or re.search(rf"(20\d\d|令和\d+)年(\d{{1,2}})月期{q}", t)
    year = None if not fy else 2018 + int(fy[1][2:]) if fy[1].startswith("令和") else int(fy[1])
    return {"code_ok": bool(re.search(rf"(コード番号|証券コード|コード)[^\d]{{0,8}}{code}(?!\d)", t)), "tanshin": "決算短信" in t,
            "period": None if not fy else f"{year}年{fy[2]}月期 " + (f"第{fy[3]}四半期" if fy[3] else "中間期" if fy[4] else "通期")}


def rank(period):
    m = re.match(r"(\d+)年(\d+)月期 (第(\d)四半期|中間期|通期)", period or "")
    return (0, 0, 0) if not m else (int(m[1]), int(m[2]), 2 if m[3] == "中間期" else 4 if m[3] == "通期" else int(m[4]))


def fresh(period):
    """四半期の終わりから137日以内（＝次の四半期の短信がまだ出ていない）なら、最新とみなす。"""
    y, m, q = rank(period)
    if not y:
        return False
    k = y * 12 + m - (4 - q) * 3                       # その四半期の終わりの月（通し番号）
    end = date(k // 12, k % 12 + 1, 1)
    return (date.today() - end).days <= 137


def order(u, text, around):
    """新しそうな順。文字や URL の年・月の大きいものを先に。"""
    ys = [int(y) for y in re.findall(r"(?<!\d)(20[12]\d)(?!\d)", " ".join([text, around, u]))] + [2000 + int(y) for y in re.findall(r"(?<!\d)(2[0-9])(?:0[1-9]|1[0-2])(?:[0-3]\d)?(?!\d)", u)]
    return max([y for y in ys if y <= 2028], default=0)


def check(found, code, notes, until):
    """見つけた PDF を新しそうな順に開き、その会社の短信かを確かめる。"""
    best, n = None, 0
    for href, (s, _, page) in sorted(found.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))[:6]:
        if time.monotonic() > until:
            break
        state, r = fetch(href)
        n += 1
        if r is None:
            notes.append(f"PDF（{urlsplit(href).netloc}）{state}")
            continue
        try:
            info = read_pdf(r.content, code)
        except Exception as e:
            info = {"note": f"PDF を読めない（{type(e).__name__}）"}
        if info.get("note"):
            notes.append(info["note"])
            continue
        if info["code_ok"] and info["tanshin"]:
            if best is None or rank(info["period"]) > rank(best["period"]):
                best = dict(page=page, pdf=href, period=info["period"])
            if fresh(best["period"]):
                break
        else:
            notes.append("短信でないか、証券コードが違う PDF")
    return best, n


def explore(code, name, seed):
    t0, n = time.monotonic(), 0
    res = dict(code=code, name=name, status="未確認", page=None, pdf=None, period=None, note="", requests=0)
    queue, seen, found, notes = [(99, 0, seed)], {seed}, {}, []
    roots = {root_of(seed)}
    home = f"https://{urlsplit(seed).netloc}/"
    tried_home = False
    trail, visited = [], []
    while n < MAX_REQ and time.monotonic() - t0 < SECONDS:
        good = sorted(found.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
        if queue and not (good and good[0][1][0] >= 2 and (not queue or max(q[0] for q in queue) < 9)):
            queue.sort(key=lambda q: (-q[0], q[1]))
            _, depth, url = queue.pop(0)
            state, r = fetch(url)
            n += 1
            if r is None:
                notes.append(f"{state}：{url}")
            elif "html" in r.headers.get("Content-Type", "html"):
                if r.encoding is None or r.encoding.lower() == "iso-8859-1":
                    r.encoding = r.apparent_encoding
                if depth == 0:
                    roots.add(root_of(r.url))
                visited.append((page_score(r.url, ""), url if url != seed else r.url))
                ls = links(r.text, r.url)
                trail.append((r.url, len(r.text), len(ls), sum(is_pdf(x[0]) for x in ls), ".pdf" in r.text, re.findall(r'src="([^"]*(?:eir|irp|xj|pronexus|irnews|ir[-_])[^"]*)"', r.text)[:3], [(x[0][-70:], x[1][:25]) for x in ls if re.search("短信|決算|業績|ライブラリ", x[1])][:7]))
                for href, text, around in ls:
                    if is_pdf(href, text):
                        s = pdf_score(href, text, around)
                        if s and href not in found:
                            found[href] = (s, order(href, text, around), r.url)
                    elif depth < MAX_DEPTH and href not in seen and root_of(href) in roots:
                        s = page_score(href, text)
                        if s >= 3:
                            seen.add(href)
                            queue.append((s, depth + 1, href))
            if not queue and not found and not tried_home and home not in seen:
                tried_home = True
                seen.add(home)
                queue.append((1, 0, home))
            continue
        break
    best, k = check(found, code, notes, t0 + SECONDS + 60)
    n += k
    if best:
        res.update(best, status="確認済み" if fresh(best["period"]) else "古い期だけ")
    else:
        res["page"] = next((v[2] for _, v in sorted(found.items(), key=lambda kv: -kv[1][0])), None)
        why = next((x for x in notes if x.startswith(("robots", "つながらない", "サイトが", "403", "429"))), "")
        if why and not found and len(notes) == n:                          # 1ページも読めなかった
            res["status"] = "この経路では読めない"
    res["note"] = "" if res["status"] == "確認済み" else "；".join(dict.fromkeys(notes))[:220] or ("短信の PDF のリンクが見つからない" if not found else "")
    res["requests"] = n
    res["_visited"] = [u for _, u in sorted(visited, key=lambda x: -x[0])]
    if "くわしく" in sys.argv:
        with lock:
            print("■", code, name, res["status"], notes[:3])
            print("   見つけた PDF", [(v[0], v[1], k[-60:]) for k, v in sorted(found.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))][:8])
            for t in trail[:6]:
                print("  ", *t)
    return res


def render(res):
    """ブラウザで描いてから読む（2回目）。短信らしいページから最大3つ。"""
    from playwright.sync_api import sync_playwright
    pages, found, notes = list(dict.fromkeys(res["_visited"]))[:3], {}, []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        tab = b.new_context(user_agent=UA, locale="ja-JP").new_page()
        for u in pages:
            name = urlsplit(u).netloc
            with lock:
                h = hosts.setdefault(name, Host(name))
            if h.rules is None or not h.rules.can_fetch(u, UA):
                continue
            with h.lock:
                time.sleep(h.gap)
                try:
                    tab.goto(u, timeout=45000, wait_until="domcontentloaded")
                    tab.wait_for_timeout(6000)
                    html = "".join(f.content() for f in tab.frames)
                except Exception as e:
                    notes.append(f"ブラウザでも開けない（{type(e).__name__}）")
                    continue
                finally:
                    h.last = time.monotonic()
            for href, text, around in links(html, u):
                s = is_pdf(href, text) and pdf_score(href, text, around)
                if s and href not in found:
                    found[href] = (s, order(href, text, around), u)
        b.close()
    best, k = check(found, res["code"], notes, time.monotonic() + 90)
    res["requests"] += len(pages) + k
    if best and rank(best["period"]) > rank(res["period"]):
        res.update(best, status="確認済み" if fresh(best["period"]) else "古い期だけ", note="" if fresh(best["period"]) else res["note"])
        res["browser"] = True
    elif notes:
        res["note"] = (res["note"] + "；" + "；".join(dict.fromkeys(notes)))[:260]
    return res


def usable(r):
    return bool(r) and r["status"] == "確認済み" and fresh(r["period"])


def safe_render(res):
    try:
        return render(res)
    except Exception as e:
        res["note"] += f"；ブラウザの失敗（{type(e).__name__}：{str(e)[:80]}）"
        return res


def main():
    seeds = {r["code"]: r["url"] for r in csv.DictReader(open(BASE / "seeds.csv", encoding="utf-8"))}
    names = {r["code"]: r["name"] for r in csv.DictReader(open("universe.csv", encoding="utf-8"))}
    old = {r["code"]: r for r in json.loads(OUT.read_text(encoding="utf-8"))["companies"]} if OUT.exists() else {}
    args = [a for a in sys.argv[1:] if a != "くわしく"]
    todo = [c for c in names if c in seeds and (not args or c in args or ("未確認" in args and old.get(c, {}).get("status") != "確認済み"))]
    with ThreadPoolExecutor(16) as ex:
        new = {r["code"]: r for r in ex.map(lambda c: explore(c, names[c], seeds[c]), todo)}
    again = [r for r in new.values() if r["status"] in ("未確認", "古い期だけ") and r["_visited"]]
    print(f"ブラウザで読み直す：{len(again)}社")
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(safe_render, again))
    for r in new.values():
        r.pop("_visited", None)
        r["checked"] = str(date.today())
    # 前に確認できたものを、今回の失敗で消さない
    merged = [new[c] if c in new and (new[c]["status"] == "確認済み" or not usable(old.get(c))) else old[c] for c in names if c in new or c in old]
    for r in merged:                                                       # 日がたって古くなったものは、確認済みから外す
        if r["status"] == "確認済み" and not usable(r):
            r["status"] = "古い期だけ"
    OUT.write_text(json.dumps(dict(about="会社ごとの決算短信の置き場。tanshin_sources.py が作る。PDF の中の証券コードで確かめたものだけが「確認済み」",
                                   companies=merged), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    from collections import Counter
    print("今回：", dict(Counter(r["status"] for r in new.values())), " 全体：", dict(Counter(r["status"] for r in merged)))
    print("確認済みの最新の期：", dict(Counter(r["period"] for r in merged if r["status"] == "確認済み").most_common()))
    print("\n確かめられなかった会社：")
    for r in merged:
        if r["status"] != "確認済み":
            print(f"- {r['code']} {r['name']}：{r['status']}。{r['note'][:160]}（置き場の候補 {r['page']}、{r['requests']}回）")


if __name__ == "__main__":
    main()
