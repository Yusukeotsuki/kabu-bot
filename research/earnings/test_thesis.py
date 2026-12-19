"""合成データによる動作確認。実際の成績には使わない。"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from research.earnings import challenge as ch
from research.earnings import thesis as th

NOW = datetime(2026, 12, 17, 17, tzinfo=th.JST)
END = datetime(2027, 4, 10, 17, tzinfo=th.JST)
NAMES = {"A": "テストA", "B": "テストB"}


@pytest.fixture
def market():
    idx = pd.bdate_range(end=NOW.date(), periods=70).append(pd.bdate_range("2026-12-18", periods=38))
    prices = pd.DataFrame(1000.0, index=idx, columns=["1306", "A", "B"])
    prices.loc[idx[85] :, "A"] = 1100
    prices.loc[idx[85] :, "B"] = 1020
    raw = pd.DataFrame(
        [
            ["A", "quarter", "2025-10", "2025-12-10", 100, 10],
            ["A", "quarter", "2026-01", "2026-03-10", 110, 10],
            ["A", "quarter", "2026-10", "2026-12-10", 120, 15],
            ["A", "quarter", "2027-01", "2027-03-10", 130, 19],
        ],
        columns=["code", "kind", "period", "day", "sales", "op"],
    )
    return raw, prices


@pytest.fixture
def facts():
    return {
        k: {"scope": k, "observed_at": NOW.isoformat(), "url": "https://example.org", "fact": "テスト"}
        for k in th.MACRO | {"A"}
    }


@pytest.fixture
def example(market, facts):
    raw, prices = market
    p = th.packet(th.load_config(), raw, prices, NAMES, facts, NOW)
    vote = {
        "driver": "durable",
        "pricing": "room",
        "p_growth": 0.6,
        "p_beat": 0.7,
        "case": "a",
        "counter": "b",
        "invalidate": "c",
        "refs": ["A", "fx"],
    }
    a = {"id": p["id"], "model": "test", "macro": "方向不明", "p_up": 0.5, "picks": {"A": vote}}
    return p, a


def test_prospective_and_both_outcomes(example, market, tmp_path):
    p, a = example
    raw, prices = market
    assert p["announcement"] == "2026-12-10" and p["as_of"] == "2026-12-17"
    assert p["candidates"][0]["op_yoy"] == 0.5
    th.save(tmp_path, p, a, NOW)
    early = th.score(tmp_path, prices, prices, raw, NOW)
    assert early["growth_count"] == early["price_days"] == 0 and early["mean_delta"] is None
    interim = th.score(tmp_path, prices, prices, raw, NOW + timedelta(days=30))
    assert interim["growth_count"] == 0 and interim["price_days"] == 1
    result = th.score(tmp_path, prices, prices, raw, END)
    assert result["growth_brier"] == pytest.approx(0.16)
    assert result["price_brier"] == pytest.approx(0.09)
    assert result["market_brier"] == 0.25
    net = 1.1 * 0.999**2 / 1.001**2 - 1
    assert result["mean_delta"] == pytest.approx(-net)
    row = result["rows"][0]
    assert row["variants"]["both"] == pytest.approx(net)
    assert row["picks"]["A"]["vs_equal"] == pytest.approx(net - 0.06)
    assert row["entry"] == "2026-12-18" and row["exit"] == str(prices.index[85].date())


def test_no_lookahead_stale_and_tamper(market, example, tmp_path, facts):
    raw, prices = market
    p, a = example
    prices.iloc[70:] = 900
    assert th.packet(th.load_config(), raw.iloc[:-1], prices, NAMES, facts, NOW) == p
    with pytest.raises(ValueError):
        th.save(tmp_path, p, a, NOW + timedelta(hours=16))
    path = th.save(tmp_path, p, a, NOW)
    with pytest.raises(FileExistsError):
        th.save(tmp_path, p, a, NOW)
    path.write_text(path.read_text().replace('"test"', '"changed"'))
    with pytest.raises(ValueError):
        th.score(tmp_path, prices, prices, raw, END)


@pytest.mark.parametrize(
    "bad", ["macro", "evidence", "future", "id", "extra", "empty", "nan", "counter", "url"]
)
def test_fail_closed(bad, example):
    packet, answer = example
    vote = answer["picks"]["A"]
    if bad == "macro":
        packet["facts"].pop("fx")
    elif bad == "future":
        packet["facts"]["A"]["observed_at"] = END.isoformat()
    elif bad == "url":
        packet["facts"]["A"]["url"] = "file:///tmp"
    elif bad == "evidence":
        vote["refs"] = ["fx"]
    elif bad == "id":
        answer["id"] = "wrong"
    elif bad == "extra":
        answer["picks"]["B"] = vote
    elif bad == "empty":
        answer["picks"] = {}
    elif bad == "nan":
        vote["p_beat"] = np.nan
    elif bad == "counter":
        vote["counter"] = " "
    if bad in ["macro", "future", "url"]:
        packet["id"] = answer["id"] = th.digest({k: v for k, v in packet.items() if k != "id"})
    with pytest.raises(ValueError):
        th.validate(packet, answer, NOW)


def test_no_trade_escalation(example):
    _, a = example
    x = a["picks"]["A"]
    assert not th.gates(a, x)["with_macro"]
    assert th.gates({**a, "p_up": 0.6}, x)["with_macro"]
    assert not th.gates({**a, "p_up": 0.6}, {**x, "driver": "mixed"})["with_macro"]
    assert not th.gates({**a, "p_up": 0.6}, {**x, "pricing": "unknown"})["with_macro"]


def test_challenge_dates_costs_and_common_sample(market):
    raw, prices = market
    cfg = th.load_config()
    start, end = prices.index[48], prices.index[-1]
    result = ch.audit(cfg, raw, prices, prices, list(NAMES), start, end)
    assert result["matched"] == 1 and not result["promotion"] and len(result["cases"]) == 8
    assert result["benchmarks"]["equal"]["total_return"] == pytest.approx(0.06)
    cases = result["cases"]
    assert cases["base"]["vs_equal"] == pytest.approx(1.1 * 0.999**2 / 1.001**2 - 1.06)
    assert cases["base"]["vs_equal"] > cases["cost_x2"]["vs_equal"]
    assert cases["shorter"]["vs_index"] < 0
    assert cases["base"]["n_trades"] == 2
    o = prices.copy()
    o.loc[prices.index[85], "A"] = np.nan
    missing = ch.audit(cfg, raw, o, prices, list(NAMES), start, end)
    assert missing["missing"] == 1 and missing["matched"] == 0
    assert missing["cases"]["base"]["n_trades"] == 2
    assert missing["cases"]["base"]["vs_equal"] is None


@pytest.mark.parametrize("n,k", [(1, 0), (2, 1), (3, 0), (3, 1), (3, 3)])
def test_selection_and_cash(n, k):
    returns = [.10, -.02, .01][:n]
    result = th.selection([{"net": v, "gates": {"with_macro": i < k}}
                           for i, v in enumerate(returns)])
    expected = sum(returns[:k]) / n - np.mean(returns)
    assert result["cash_part"] + result["selection_part"] == pytest.approx(expected)
    if (n, k) == (3, 1):
        assert result["selection"] == pytest.approx(.07)
    else:
        assert result["selection"] is None
