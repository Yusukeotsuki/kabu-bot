"""置き場を確認できた会社の短信に、「通期の営業利益の会社予想」が載っているかを確かめる（op-v2 の対象を決めるため）

書いた人：Claude、2026-12-23。残すのは、有無と見出しの呼び名だけ。PDF と本文は保存しない。

    tools/lab.sh research/lab/op_guidance.py
"""
import importlib.util
import json
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location("tanshin_sources", "research/lab/tanshin_sources.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
OUT = Path("research/earnings/sources/op_guidance.json")
OTHER = r"(コア|調整後|実質|事業)(連結)?営業利益|事業利益"


def judge(text):
    """1〜3枚目の業績予想の表から (営業利益の列があるか, 見出し, 通期の行)。見出しと通期の行の両方が読めたときだけ判定する。"""
    for row in re.finditer(r"通\s*期\s*((?:[-△▲~〜]?\s*[\d,.]+\s*|[-—―–]\s*){3,})", text):
        head = re.sub(r"\s", "", text[max(0, row.start() - 260):row.start()])
        head = head[:head.rfind("百万円") + 3]                      # 単位の行まで
        start = [x.start() for x in re.finditer(r"売上高|売上収益|営業収益", head)] or [x.start() for x in re.finditer("親会社", head)][:1]
        if "百万円" in head and start:
            head = head[start[-1]:]
            return "営業利益" in re.sub(OTHER, "", head), head.split("百万円")[0][:110], re.sub(r"\s+", " ", row[1])[:90]
    return None, "", ""


def pdfium(body, ocr=False):
    import pypdfium2
    out = []
    for i, page in enumerate(pypdfium2.PdfDocument(body)):
        if i == 3 or (ocr and i == 1):
            break
        if ocr:
            page.render(scale=3).to_pil().save("/tmp/page.png")
            out.append(subprocess.run(["tesseract", "/tmp/page.png", "-", "-l", "jpn", "--psm", "6"], capture_output=True, text=True).stdout)
        else:
            out.append(page.get_textpage().get_text_range())
    return re.sub(r"\s+", " ", m.norm(" ".join(out)))


lock = threading.Lock()


def one(r):
    state, res = m.fetch(r["pdf"])
    if res is None:
        return dict(code=r["code"], name=r["name"], op=None, how="", head="", note=state), ""
    with lock:
        for how in ("文字", "画像の読み取り"):
            text = pdfium(res.content, how != "文字")
            op, head, row = judge(text)
            if op is not None:
                break
    if op is None:
        k = text.find("業績予想")
        row = "見つからない：" + text[max(0, k):k + 420]
    return dict(code=r["code"], name=r["name"], op=op, how=how, head=head), row


def main():
    fin = {"7181", "7182", "8306", "8308", "8309", "8316", "8411", "8591", "8604", "8630", "8697", "8725", "8750", "8766"}
    rows = [r for r in json.loads(Path("research/earnings/sources/tanshin.json").read_text(encoding="utf-8"))["companies"]
            if r["status"] == "確認済み" and "年3月期" in r["period"] and r["code"] not in fin]
    subprocess.run("sudo apt-get -qq install -y tesseract-ocr tesseract-ocr-jpn >/dev/null 2>&1", shell=True)
    with ThreadPoolExecutor(12) as ex:
        out = list(ex.map(one, rows))
    OUT.write_text(json.dumps(dict(about="通期の営業利益の会社予想が短信の1〜3枚目にあるか。op_guidance.py が作る", companies=[x for x, _ in out]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for x, row in out:
        print(x["code"], x["name"], {True: "あり", False: "なし", None: "不明"}[x["op"]], "｜", x["how"], x["head"], "｜", row)


if __name__ == "__main__":
    main()
