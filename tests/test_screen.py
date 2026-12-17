"""決算の数字でふるいにかける計算（kabu/jquants.py、fundamentals.py、screen.py）の確認。

株価も決算の数字も、すべて乱数で作ったもの。J-Quants には接続しない。
"""

import json

import numpy as np
import pandas as pd
import pytest

from kabu import data, fundamentals, jquants, screen

CFG = {
    "account": {"initial_cash": 1_500_000, "lot_size": 100},
    "costs": {"commission_bps": 10, "slippage_bps": 10},
    "risk": {"max_positions": 5, "max_position_weight": 0.25, "max_drawdown_stop": 0.25},
    "data": {"benchmark": "1306"},
}
CODES = [str(1000 + i) for i in range(40)]
# 3月期の会社：四半期ごとの開示日と、期間の終わり
QUARTERS = [("1Q", "06-30", "08-05"), ("2Q", "09-30", "11-05"), ("3Q", "12-31", "02-05"), ("FY", "03-31", "05-10")]


def _row(code, typ, fy_end_year, per_end, disc, sales, op, f_op, eps, bps, doc=None):
    is_fy = typ == "FY"
    return {"DiscDate": disc, "DiscTime": "15:30:00", "Code": code + "0", "DiscNo": disc.replace("-", "") + code,
            "DocType": doc or f"{typ}FinancialStatements_Consolidated_JP", "CurPerType": typ,
            "CurPerEn": per_end, "CurFYEn": f"{fy_end_year}-03-31", "NxtFYEn": f"{fy_end_year + 1}-03-31" if is_fy else "",
            "Sales": str(sales), "OP": str(op), "NP": str(op * 0.7), "EPS": str(eps), "BPS": str(bps), "EqAR": "0.45",
            "FSales": "" if is_fy else str(sales * 4), "FOP": "" if is_fy else str(f_op),
            "FEPS": "" if is_fy else str(eps * 4), "FNP": "",
            "NxFSales": str(sales * 1.05) if is_fy else "", "NxFOP": str(f_op) if is_fy else "",
            "NxFEPS": str(eps * 1.05) if is_fy else "", "NxFNp": ""}


def make_records(codes=CODES, seed=0, fy_years=(2025, 2026, 2027)):
    """fy_years は3月に終わる年度の年。年度ごとに4回の開示を作る。"""
    rng = np.random.default_rng(seed)
    out = []
    for code in codes:
        growth = rng.uniform(-0.1, 0.3)
        base, eps0, bps = rng.uniform(50, 500), rng.uniform(20, 200), rng.uniform(500, 3000)
        for k, fy in enumerate(fy_years):
            year_op = base * (1 + growth) ** k
            for q, (typ, per, disc) in enumerate(QUARTERS, start=1):
                y_per = fy if typ in ("FY",) else fy - 1
                per_end = f"{y_per}-{per}" if typ != "3Q" else f"{fy - 1}-{per}"
                disc_year = fy if typ in ("3Q", "FY") else fy - 1
                cum = year_op * q / 4 * rng.uniform(0.9, 1.1)
                f_op = year_op * (1.05 if typ == "FY" else 1.0)
                out.append(_row(code, typ, fy, per_end, f"{disc_year}-{disc}", cum * 10, cum, f_op, eps0 * q / 4, bps))
    return out


@pytest.fixture(scope="module")
def market():
    opens, closes = data.make_synthetic(CODES, "1306", n_days=1100, seed=3, end="2026-12-11")
    return opens, closes


def test_to_frame_reads_strings_and_unifies_forecasts():
    f = fundamentals.to_frame(make_records(CODES[:2]))
    assert f["code"].iloc[0] == "1000" and f["OP"].dtype == float and (f["kind"] == "fs").all()
    q = f[f["CurPerType"] == "1Q"].iloc[0]
    fy = f[f["CurPerType"] == "FY"].iloc[0]
    assert q["f_fy"] == q["CurFYEn"] and q["f_op"] == q["FOP"]
    assert fy["f_fy"] == fy["NxtFYEn"] and fy["f_op"] == fy["NxFOP"] and np.isnan(fy["FOP"])
    assert fundamentals.to_frame([]).empty


def test_snapshot_uses_only_statements_disclosed_before_the_day():
    f = fundamentals.to_frame(make_records(CODES[:1]))
    disc = pd.Timestamp("2025-11-05")                         # 2Q の開示日
    on_day = fundamentals.snapshot(f, disc)
    next_day = fundamentals.snapshot(f, disc + pd.Timedelta(days=1))
    assert on_day["disc"] == pd.Timestamp("2025-08-05")       # 開示の当日は、まだ使わない
    assert next_day["disc"] == disc


def test_snapshot_is_unchanged_by_later_disclosures():
    recs = make_records(CODES[:1])
    asof = pd.Timestamp("2026-03-01")
    base = fundamentals.snapshot(fundamentals.to_frame(recs), asof)
    changed = [dict(r, OP="999999", FOP="1", NxFOP="1", EPS="9999") if r["DiscDate"] >= "2026-03-01" else r for r in recs]
    assert fundamentals.snapshot(fundamentals.to_frame(changed), asof) == base


def test_growth_progress_and_revision():
    rows = [_row("1000", "2Q", 2025, "2024-09-30", "2024-11-05", 1000, 100, 250, 50, 1000),
            _row("1000", "1Q", 2026, "2025-06-30", "2025-08-05", 600, 60, 250, 30, 1000),
            _row("1000", "2Q", 2026, "2025-09-30", "2025-11-05", 1200, 150, 300, 80, 1000)]
    snap = fundamentals.snapshot(fundamentals.to_frame(rows), pd.Timestamp("2025-12-01"))
    assert snap["sales_yoy"] == pytest.approx(0.2) and snap["op_yoy"] == pytest.approx(0.5)
    assert snap["progress"] == pytest.approx(150 / 300 - 0.5)
    assert snap["revision"] == pytest.approx(300 / 250 - 1)   # 同じ年度の予想が 250 → 300
    assert snap["f_eps"] == pytest.approx(320) and snap["equity_ratio"] == pytest.approx(0.45)
    # 古すぎる決算は使わない
    assert fundamentals.snapshot(fundamentals.to_frame(rows), pd.Timestamp("2026-06-01")) is None


def test_per_share_figures_follow_later_splits():
    rows = [_row("1000", "2Q", 2026, "2025-09-30", "2025-11-05", 1200, 150, 300, 80, 1000)]
    splits = pd.Series({pd.Timestamp("2025-10-01"): 2.0, pd.Timestamp("2025-12-20"): 5.0})
    snap = fundamentals.snapshot(fundamentals.to_frame(rows), pd.Timestamp("2026-01-10"), splits)
    assert snap["f_eps"] == pytest.approx(320 / 5) and snap["bps"] == pytest.approx(1000 / 5)   # 開示より後の分割だけ


def test_cross_section_scores_and_guards(market):
    _, closes = market
    f = fundamentals.to_frame(make_records())
    asof = pd.Timestamp("2026-03-02")
    cs = fundamentals.cross_section(f, asof, closes, closes, {}, CODES)
    assert cs["score"].notna().sum() >= 30 and cs["score"].between(0, 1).all()
    assert set(fundamentals.GROUPS) <= set(cs.columns)
    # 株価に対して利益が大きすぎる（株数のずれが疑われる）ものは、割安の材料にしない
    tiny = closes.copy()
    tiny["1000"] = 1.0
    assert np.isnan(fundamentals.cross_section(f, asof, closes, tiny, {}, CODES).loc["1000", "earn_yield"])
    # あとの日の株価を変えても、点数は変わらない
    later = closes.copy()
    later.loc[later.index > asof] *= 2
    pd.testing.assert_series_equal(cs["score"], fundamentals.cross_section(f, asof, later, later, {}, CODES)["score"])


def test_study_and_simulation_run_end_to_end(market, tmp_path):
    opens, closes = market
    f = fundamentals.to_frame(make_records())
    frames = {"Open": opens, "Close": closes}
    res = screen.run(CFG, f, frames, closes, {}, CODES, meta={"fetched_on": "合成"})
    s = res["study"]["summary"]
    assert s["n_months"] >= 12 and set(s["groups"]) == set(fundamentals.GROUPS)
    assert s["cum"]["top_net"] <= s["cum"]["top"]             # コストを引いて良くなることはない
    assert res["sim"]["screen"]["n_trades"] > 0 and res["sim"]["start"] == s["start"]
    assert res["study"]["summary_complete"]["n_months"] <= s["n_months"]
    text = screen.to_markdown(res)
    assert "上位5分の1" in text and "1000" not in text.replace("150万円", "").replace("100株", "")   # 銘柄ごとの数字は書かない
    screen.write(res, tmp_path)
    saved = json.loads((tmp_path / "research_screen.json").read_text(encoding="utf-8"))
    assert "months" in saved["study"]


def test_forward_returns_use_next_open(market):
    """点数を付けた日の翌営業日の始値から、次の入れ替えの翌営業日の始値まで。"""
    opens, closes = market
    f = fundamentals.to_frame(make_records())
    base = screen.study(f, opens, closes, closes, {}, CODES, 0.002, since="2025-12-01")["months"]
    first = pd.Timestamp(base[0]["date"])
    i = closes.index.get_loc(first)
    bumped = opens.copy()
    bumped.iloc[i] *= 3                                       # 点数を付けた当日の始値は、損益に関係しない
    again = screen.study(f, bumped, closes, closes, {}, CODES, 0.002, since="2025-12-01")["months"]
    assert again[0]["all"] == pytest.approx(base[0]["all"])
    bumped = opens.copy()
    bumped.iloc[i + 1] *= 2                                   # 翌営業日の始値は、入る値段になる
    again = screen.study(f, bumped, closes, closes, {}, CODES, 0.002, since="2025-12-01")["months"]
    assert again[0]["all"] == pytest.approx((1 + base[0]["all"]) / 2 - 1)


def test_empty_fundamentals_give_a_report_that_says_so():
    res = screen.run(CFG, fundamentals.to_frame([]), {}, pd.DataFrame(), {}, CODES)
    assert "取得できていない" in screen.to_markdown(res)


# ---- J-Quants の呼び出し（作り物の応答で確かめる）----

class FakeResponse:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        return self.responses.pop(0)


def _client(responses, **kw):
    waits = []
    session = FakeSession(responses)
    now = [0.0]
    c = jquants.Client("SECRET-KEY", session=session, sleep=lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)),
                       clock=lambda: now[0], **kw)
    return c, session, waits


def test_client_follows_pages_and_sends_the_key_only_in_the_header():
    c, session, _ = _client([FakeResponse(200, {"data": [{"a": 1}], "pagination_key": "p2"}),
                             FakeResponse(200, {"data": [{"a": 2}]})])
    assert c.fin_summary("7203") == [{"a": 1}, {"a": 2}]
    assert session.calls[0][0].endswith("/v2/fins/summary") and session.calls[0][1] == {"code": "7203"}
    assert session.calls[1][1] == {"code": "7203", "pagination_key": "p2"}
    assert all(h == {"x-api-key": "SECRET-KEY"} for _, _, h in session.calls)
    assert all("SECRET-KEY" not in json.dumps(p) and "SECRET-KEY" not in u for u, p, _ in session.calls)


def test_client_spaces_calls_and_retries_after_rate_limit():
    c, _, waits = _client([FakeResponse(200, {"data": []}), FakeResponse(429), FakeResponse(200, {"data": []})])
    c.fin_summary("1000")
    c.fin_summary("1001")
    assert waits[0] == pytest.approx(12.5) and 60 in waits    # 1分に5回の間隔、上限に当たったら60秒待つ


def test_errors_never_contain_the_key(monkeypatch):
    c, _, _ = _client([FakeResponse(403, {"message": "SECRET-KEY is invalid"})])
    with pytest.raises(jquants.JQuantsError) as e:
        c.fin_summary("1000")
    assert "SECRET-KEY" not in str(e.value) and "403" in str(e.value)
    monkeypatch.delenv(jquants.KEY_ENV, raising=False)
    with pytest.raises(jquants.JQuantsError):
        jquants.Client()


def test_fetch_skips_fresh_files_and_never_needs_a_key_for_them(tmp_path, monkeypatch):
    monkeypatch.delenv(jquants.KEY_ENV, raising=False)
    (tmp_path / "summary_1000.json").write_text(json.dumps([{"Code": "10000"}]), encoding="utf-8")
    info = jquants.fetch_summaries(["1000"], tmp_path, progress=lambda *_: None)
    assert info == {"fetched": 0, "failed": []}
    assert jquants.load_summaries(["1000", "1001"], tmp_path) == [{"Code": "10000"}]
