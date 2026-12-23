"""置き場の一覧の、期の見分けとリンクの見分けを確かめる（合成の HTML だけを使う）。"""
import importlib.util
from datetime import date

import pytest

pytest.importorskip("bs4")
spec = importlib.util.spec_from_file_location("tanshin_sources", "research/lab/tanshin_sources.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Day(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 23)


def test_fresh(monkeypatch):
    monkeypatch.setattr(m, "date", Day)
    assert all(m.fresh(p) for p in ("2027年3月期 第2四半期", "2027年3月期 中間期", "2027年2月期 第2四半期", "2026年12月期 第3四半期"))
    assert not any(m.fresh(p) for p in (None, "2027年3月期 第1四半期", "2026年3月期 通期", "2022年3月期 第1四半期"))


def test_links():
    html = '<h3>決算短信</h3><li>決算短信 <a href="x_261105.pdf">PDF</a></li><a href="/download_file/view/1">決算短信（2026年10月）</a><a href="/a.pdf">決算説明会資料</a>'
    found = {u: m.pdf_score(u, t, a) for u, t, a in m.links(html, "https://example.co.jp/ir/") if m.is_pdf(u, t)}
    assert found["https://example.co.jp/ir/x_261105.pdf"] == 2
    assert found["https://example.co.jp/download_file/view/1"] == 3
    assert found["https://example.co.jp/a.pdf"] == 0


def test_old_result_is_not_kept(monkeypatch):
    monkeypatch.setattr(m, "date", Day)
    assert not m.usable({"status": "確認済み", "period": "2022年3月期 第1四半期"})
    assert m.usable({"status": "確認済み", "period": "2027年3月期 第2四半期"})
