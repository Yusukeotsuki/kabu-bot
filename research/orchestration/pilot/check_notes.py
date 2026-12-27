"""SUBARU FY2026 英語財務報告書のPDF 54ページ限定。入力は同ページの抽出テキスト。"""
import re
import sys
from pathlib import Path


def extract(page):
    text = " ".join(page.split())
    anchors = ["23. Selling, general and administrative expenses",
               "24. Other income and other expenses"]
    if any(text.count(key) != 1 for key in anchors):
        raise ValueError("確認できない注記")
    first, sep, second = text.split(anchors[0], 1)[1].partition(anchors[1])
    if not sep:
        raise ValueError("注記の順序が異なる")
    def amount(section, label, number):
        if "Millions of yen" not in section or "March 31, 2026" not in section:
            raise ValueError("単位または年度を確認")
        hits = re.findall(re.escape(label) + r"\*?\s+[－—–-]\s+" + number, section)
        if len(hits) != 1:
            raise ValueError("費目、符号、列または件数が不明")
        return int(hits[0].replace(",", ""))

    reversal = amount(first, "Reversal of provision of allowance for vehicle environmental control",
                      r"\(([0-9]{1,3}(?:,[0-9]{3})+)\)")
    loss = amount(second, "Loss on environmental regulations in the United States",
                  r"([0-9]{1,3}(?:,[0-9]{3})+)(?=\s|$)")
    return {"note23_expense": -reversal, "note24_expense": loss,
            "net_expense_million_jpy": loss-reversal}


if __name__ == "__main__":
    print(extract(Path(sys.argv[1]).read_text(encoding="utf-8")))
