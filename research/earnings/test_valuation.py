"""架空データの単体試験。実績には含めない。"""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from . import valuation as v

NOW = datetime(2026, 5, 1, 18, tzinfo=v.JST)
END = datetime(2027, 6, 1, 18, tzinfo=v.JST)


def source(at):
    return dict(url="https://example.org/test", published_at=at.isoformat(), observed_at=at.isoformat())


@pytest.fixture
def packet():
    stocks = {}
    for i, code in enumerate("ABC"):
        stocks[code] = dict(fy_end="2027-03-31", close=100, shares=10, net_claims=100,
                            multiple=10, multiple_basis="同業", driver="数量", counter="納期",
                            bear=50, base=100+10*i, bull=150, company=120-10*i,
                            prior=90, consensus=115 if i else None,
                            sources={k: source(NOW) for k in ("financials", "quote", "multiple", *v.REFERENCES)})
    return dict(day="2026-05-01", model="test", protocol="v1", stocks=stocks)


@pytest.fixture
def market():
    p = pd.DataFrame(100., index=pd.bdate_range("2026-05-01", periods=65), columns=["A","B","C","1306"])
    p.iloc[61:, :3] = [90., 100., 110.]
    return p


def test_paired_errors_and_rank(tmp_path, packet, market):
    values = v.record(tmp_path, packet, "ABC", NOW)
    assert values["B"]["implied_op"] == 110
    assert values["B"]["base"]["price"] == 100
    assert values["C"]["base"]["gap"] == pytest.approx(.1)
    actual = [dict(code=k, fy_end="2027-03-31", op=op, kind="initial", **source(END))
              for k, op in zip("ABC", [100,110,120])]
    actual.append(dict(actual[0], kind="correction", op=999))
    early = v.score(tmp_path, actual, market, market, NOW)
    assert early["pending_actual"] == 3 and early["price_days"]["pending"] == 1
    result = v.score(tmp_path, actual, market, market, END)
    assert result["coverage"] == 1 and result["mean_rank_ic"] == pytest.approx(1)
    assert result["paired"]["consensus"]["n"] == 2
    x = result["paired"]["company"]
    assert x["mean_rank_lift"] == pytest.approx(2)
    assert x["ref_wape"] == pytest.approx(40/330) and x["model_wape"] == 0
    assert result["days"][0]["stocks"]["C"]["net"] == pytest.approx(1.1*(9990/10010)**2-1)
    market.iloc[62:] = 5000
    assert v.score(tmp_path, actual, market, market, END) == result


def test_missing_and_tamper(tmp_path, packet, market):
    v.record(tmp_path, packet, "ABC", NOW)
    with pytest.raises(ValueError):
        v.record(tmp_path, packet, "ABC", NOW)
    market.iloc[61, 1] = float("nan")
    assert v.score(tmp_path, [], market, market, END)["price_days"]["missing"] == 1
    path = next(tmp_path.glob("*.json"))
    path.write_text(path.read_text().replace("test", "other"))
    with pytest.raises(ValueError):
        v.score(tmp_path, [], market, market, END)


@pytest.mark.parametrize("bad", ["future", "late", "negative", "order", "no_source"])
def test_invalid_inputs(tmp_path, packet, bad):
    x = packet["stocks"]["A"]
    if bad == "future":
        x["sources"]["quote"] = source(NOW+timedelta(minutes=1))
    if bad == "negative":
        x["shares"] = -1
    if bad == "order":
        x["bear"] = 120
    if bad == "no_source":
        del x["sources"]["company"]
    with pytest.raises((ValueError, KeyError)):
        v.record(tmp_path, packet, "ABC", NOW+timedelta(hours=16 if bad=="late" else 0))
    assert not list(tmp_path.iterdir())


def test_zero_and_loss(tmp_path, packet, market):
    v.record(tmp_path, packet, "ABC", NOW)
    actual = [dict(code="A", fy_end="2027-03-31", op=0, kind="initial", **source(END))]
    r = v.score(tmp_path, actual, market, market, END)
    assert r["paired"]["company"]["model_wape"] is None
    assert r["days"][0]["stocks"]["A"]["abs_error"] == 100
    with pytest.raises(ValueError):
        v.score(tmp_path, actual * 2, market, market, END)


def test_flat_cost_and_tied_ranks(tmp_path, packet, market):
    market[:] = 100.
    v.record(tmp_path, packet, "ABC", NOW)
    r = v.score(tmp_path, [], market, market, END)
    assert r["days"][0]["index"] == pytest.approx((.999/1.001)**2-1)
    assert r["rank_days"] == 0 and r["mean_rank_ic"] is None
