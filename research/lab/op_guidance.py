"""置き場を確認できた会社の短信に、「通期の営業利益の会社予想」が載っているかを確かめる（op-v2 の対象を決めるため）

書いた人：Claude、2026-12-23。残すのは、有無と見出しの呼び名だけ。PDF と本文は保存しない。

    tools/lab.sh research/lab/op_guidance.py
"""
import importlib.util
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location("tanshin_sources", "research/lab/tanshin_sources.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
OUT = Path("research/earnings/sources/op_guidance.json")
OTHER = r"(コア|調整後|実質|事業)(連結)?営業利益|事業利益"


def judge(text):
    """1枚目の業績予想の表から (営業利益の列があるか, 見出し, 通期の行)。text は空白を1つに縮めたもの。"""
    heads = [x for x in re.finditer(r"業績予想\s*\(", text)] or list(re.finditer(r"業績予想", text))
    for h in heads:
        part = text[h.start():h.start() + 900]
        row = re.search(r"通\s*期\s*((?:[-△▲~〜]?\s*[\d,.]+[%円銭]?\s*|[-—―–]\s*){3,})", part)
        if row:
            head = part[:row.start()]
            squeezed = re.sub(r"\s", "", head)
            return "営業利益" in re.sub(OTHER, "", squeezed), re.sub(r"^.*?\)", "", squeezed)[-80:], re.sub(r"\s+", " ", row[1])[:90]
    # 表が本文と離れて取り出される PDF：「通期」の前後を見る
    for t in re.finditer(r"通\s*期", text):
        near = text[max(0, t.start() - 330):t.start() + 330]
        head = re.sub(r"\s", "", near)
        if len(re.findall(r"\d{1,3}(?:,\d{3})+", text[t.start():t.start() + 330])) >= 3 and re.search(r"(売上|収益|収入)", head) and "1株" in head:
            return "営業利益" in re.sub(OTHER, "", head), head[-200:-60], re.sub(r"\s+", " ", text[t.start():t.start() + 120])
    return None, "", re.sub(r"\s+", " ", text[heads[-1].start():][:200]) if heads else ""


def layout(reader):
    """紙面の並びのまま取り出す（ふつうの取り出しで表が見つからないとき）。"""
    out = []
    for p in reader.pages[:3]:
        try:
            out.append(p.extract_text(extraction_mode="layout") or "")
        except Exception:
            out.append("")
    return re.sub(r"\s+", " ", m.norm(" ".join(out)))


def lines(body):
    """目で確かめる用：通期の行と、その上の見出しを、文字の位置から組み直す。画面に出すだけで、残さない。"""
    import pdfplumber
    with pdfplumber.open(io.BytesIO(body)) as pdf:
        for page in pdf.pages[:2]:
            words = page.extract_words(keep_blank_chars=False)
            tops = [w for i, w in enumerate(words) if re.match(r"通期?$|通期", m.norm(w["text"])) and
                    sum(bool(re.search(r"\d,\d{3}", m.norm(v["text"]))) for v in words if abs(v["top"] - w["top"]) < 4) >= 2]
            if tops:
                y = tops[0]["top"]
                rows = {}
                for w in words:
                    if y - 45 < w["top"] < y + 5:
                        rows.setdefault(round(w["top"] / 4), []).append((w["x0"], m.norm(w["text"])))
                return " ⏎ ".join(" ".join(t for _, t in sorted(v)) for _, v in sorted(rows.items()))
    return ""


def one(r):
    from pypdf import PdfReader
    state, res = m.fetch(r["pdf"])
    if res is None:
        return dict(code=r["code"], name=r["name"], op=None, note=state), ("",)
    reader = PdfReader(io.BytesIO(res.content))
    if reader.is_encrypted:
        reader.decrypt("")
    text = re.sub(r"\s+", " ", m.norm(" ".join((p.extract_text() or "") for p in reader.pages[:3])))
    op, head, row = judge(text)
    if op is None:
        op, head, row = judge(layout(reader))
    return dict(code=r["code"], name=r["name"], op=op, head=head), (row, lines(res.content))


def main():
    fin = {"7181", "7182", "8306", "8308", "8309", "8316", "8411", "8591", "8604", "8630", "8697", "8725", "8750", "8766"}
    rows = [r for r in json.loads(Path("research/earnings/sources/tanshin.json").read_text(encoding="utf-8"))["companies"]
            if r["status"] == "確認済み" and "年3月期" in r["period"] and r["code"] not in fin]
    with ThreadPoolExecutor(12) as ex:
        out = list(ex.map(one, rows))
    OUT.write_text(json.dumps(dict(about="通期の営業利益の会社予想が短信の1〜3枚目にあるか。op_guidance.py が作る", companies=[x for x, _ in out]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for x, row in out:
        print(x["code"], x["name"], {True: "あり", False: "なし", None: "不明"}[x["op"]], "｜", x.get("head", x.get("note"))[-60:], "｜", *row)


if __name__ == "__main__":
    main()
