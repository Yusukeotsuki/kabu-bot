"""合成データによる動作確認。成績には使用しない。"""


import numpy as np
import pandas as pd
import pytest

from research.earnings import events as ep
from kabu.runner import load_config, new_sim


def disclosures(*records):
    return pd.DataFrame(records, columns=["code", "kind", "period", "day", "sales", "op"])


@pytest.fixture
def cfg():
    config = load_config()
    config["account"]["initial_cash"] = 1_500_000
    return config


@pytest.fixture
def prices():
    idx = pd.bdate_range("2026-01-05", periods=50)
    return pd.DataFrame(1000.0, index=idx, columns=["A", "B", "1306"])


def test_forecast_same_year_only_and_prior_positive():
    d = disclosures(
        ("A", "forecast", "2026-03", "2025-11-05", None, 10),
        ("A", "forecast", "2027-03", "2026-05-01", None, 100),
        ("A", "forecast", "2027-03", "2026-08-03", None, 120),
        ("A", "forecast", "2027-03", "2026-08-03", None, 105),
        ("A", "forecast", "2027-03", "2026-11-06", None, 95),
        ("B", "forecast", "2027-03", "2026-05-01", None, -1),
        ("B", "forecast", "2027-03", "2026-08-03", None, 2),
    )
    result = ep.signals(d, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-01"))
    assert [x["hit"] for x in result] == [True, False]
    assert result[0]["change"] == pytest.approx(0.05)
    assert ep.signals(d, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-01")) == result[:1]


@pytest.mark.parametrize(
    "sales,op,hit", [(105, 11, True), (120, 11, False), (90, 11, False), (101, 8, False)]
)
def test_yoy_and_margin(sales, op, hit):
    d = disclosures(
        ("A", "quarter", "2025-03", "2025-05-01", 100, 10),
        ("A", "quarter", "2026-03", "2026-05-01", sales, op),
        ("A", "quarter", "2026-03", "2026-05-07", 200, 30),
    )
    events = ep.signals(d, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-08-01"))
    assert len(events) == 1 and events[0]["hit"] == hit


def test_next_open_costs_and_missing(cfg, prices):
    events = [{"day": prices.index[1], "code": "A", "hit": True}]
    prices.loc[prices.index[2], "A"] = 1100
    prices.loc[prices.index[7], "A"] = 1210
    costs = new_sim(cfg).costs
    row = ep.outcomes(events, prices, "1306", costs, 5)[0]
    assert row["net"] == pytest.approx(1.1 * 0.999**2 / 1.001**2 - 1)
    assert row["entry"] == str(prices.index[2].date())
    prices.loc[prices.index[7], "A"] = np.nan
    assert ep.outcomes(events, prices, "1306", costs, 5)[0]["status"] == "missing"
    assert ep.outcomes(events, prices.iloc[:7], "1306", costs, 5)[0]["status"] == "pending"
    assert ep.describe([])["mean_excess"] is None


def test_exit_after_twenty_days_without_extension(cfg, prices):
    events = [{"day": prices.index[i], "code": "A", "hit": True, "change": 0.1} for i in (1, 6)]
    result = ep.account(cfg, events, prices, prices)
    buy, sell = result["trades"]
    assert buy["date"] == str(prices.index[2].date()) and buy["shares"] == 200
    assert sell["date"] == str(prices.index[22].date()) and sell["pnl"] < 0
    assert result["positions"] == 0 and result["costs_paid"] > 0


def test_missing_exit_and_loss_stop(cfg, prices):
    events = [{"day": prices.index[0], "code": "A", "hit": True, "change": 0.1}]
    opens = prices.copy()
    opens.loc[prices.index[21], "A"] = np.nan
    result = ep.account(cfg, events, opens, prices)
    assert result["trades"][-1]["date"] == str(prices.index[22].date())
    cfg["risk"]["max_drawdown_stop"] = 0.02
    prices.loc[prices.index[4] :, "A"] = 700
    stop = ep.account(cfg, events, prices, prices)
    assert stop["halted_on"] == str(prices.index[4].date())
    assert stop["trades"][-1]["date"] == str(prices.index[5].date())


def test_asof_isolation_and_sensitivity(cfg, prices):
    raw = disclosures(
        ("A", "forecast", "2026-03", "2025-11-01", None, 80),
        ("A", "forecast", "2026-03", "2026-01-07", None, 100),
        ("B", "forecast", "2026-03", "2026-02-24", None, 100),
    )
    prices.loc[prices.index[8] :, "A"] = 1100
    start, end = prices.index[1], prices.index[30]
    result = ep.evaluate(cfg, raw, prices, prices, start, end)
    prices.iloc[31:] = 5000
    assert ep.evaluate(cfg, raw.iloc[:2], prices, prices, start, end) == result
    study = result["groups"]["revision"]
    assert study["diagnostics"]["winners"] == ["A"]
    assert study["diagnostics"]["cases"]["omit_top_1"]["n_trades"] == 0
    assert study["diagnostics"]["cases"]["double_cash"]["n_trades"] == 2
    assert cfg["account"]["initial_cash"] == 1_500_000
    assert study["windows"]["20"]["signal"]["beat_rate"] == 1
    cfg["costs"]["commission_bps"] = 0
    with pytest.raises(ValueError):
        ep.evaluate(cfg, raw, prices, prices, start, end)


def test_delay_uses_common_observations_and_same_horizon(prices, cfg):
    events = [{"day": prices.index[0], "code": k, "hit": True} for k in ["A", "B"]]
    prices.loc[prices.index[6], "A"] = 800
    prices.loc[prices.index[21], "B"] = np.nan
    check = ep.timing_check(events, prices, "1306", new_sim(cfg).costs)
    assert check["immediate"]["n"] == check["delayed"]["n"] == 1
    assert check["immediate"]["net"] < 0
    assert check["delayed"]["net"] == pytest.approx(1.25 * 0.999**2 / 1.001**2 - 1)


def test_cleaning_is_causal(prices):
    changed = prices.copy()
    changed.iloc[-3:-1, 0] /= 10
    o, c, masked = ep.clean_prices(prices, changed)
    assert len(masked) == 2 and c.iloc[-3:-1, 0].isna().all()
    assert c.iloc[-1, 0] == prices.iloc[-1, 0]
    assert o.equals(prices)
    _, prefix, _ = ep.clean_prices(None, changed.iloc[:-2])
    pd.testing.assert_frame_equal(prefix, c.iloc[:-2])


def test_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ep.local_path("work/test.json") == tmp_path / "work/test.json"
    for bad in ["reports/a.json", "work/../state/a.json", "decisions/a.json"]:
        with pytest.raises(ValueError):
            ep.local_path(bad)
    (tmp_path / "work").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        ep.local_path("work/a.json")
