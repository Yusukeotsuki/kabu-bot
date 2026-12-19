"""合成価格での動作確認。運用実績ではない。"""

import numpy as np
import pandas as pd
import pytest

from research.earnings import continuation as co
from kabu.runner import load_config


@pytest.fixture
def cfg():
    config = load_config()
    config["account"]["initial_cash"] = 1_500_000
    return config


@pytest.fixture
def panel():
    d = pd.bdate_range("2025-01-01", periods=55)
    codes = [k for v in co.THEMES.values() for k in v]
    return pd.DataFrame(1000.0, index=d, columns=["1306", "A", "B"] + codes)


@pytest.fixture
def raw(panel):
    return pd.DataFrame(
        [
            ["A", "quarter", "2023-12", "2024-01-31", 100, 10],
            ["A", "quarter", "2024-12", str(panel.index[25].date()), 110, 20],
            ["B", "quarter", "2023-12", "2024-01-31", 100, 10],
            ["B", "quarter", "2024-12", str(panel.index[25].date()), 110, 20],
        ],
        columns=["code", "kind", "period", "day", "sales", "op"],
    )


@pytest.mark.parametrize(
    "last,expected",
    [
        (1001, "pullback"),
        (1000, "other"),
        (1100, "other"),
        (1200, "other"),
        (900, "other"),
        (np.nan, "missing"),
    ],
)
def test_pullback_path(panel, last, expected):
    e = {"code": "A", "day": panel.index[0]}
    panel.loc[panel.index[2], "A"] = 1100
    panel.loc[panel.index[5], "A"] = last
    assert co.classify(panel.iloc[:5], e) == ("pending", None)
    assert co.classify(panel, e) == (expected, panel.index[5])
    panel.iloc[6:] = 20
    assert co.classify(panel, e) == (expected, panel.index[5])


def test_execution_and_matched_sample(panel, cfg, raw):
    closes = panel.copy()
    closes.loc[panel.index[26], "A"] = 1100
    closes.loc[panel.index[30], "A"] = 1050
    panel.loc[panel.index[31], "A"] = 1030
    panel.loc[panel.index[46], "A"] = 1110
    stats = co.study(cfg, raw, panel, closes)["quarter"]
    assert stats["matched"]["pullback"]["n"] == stats["matched"]["other"]["n"] == 1
    assert stats["matched"]["pullback"]["net"] == pytest.approx(1110 / 1030 * 0.999**2 / 1.001**2 - 1)
    buy, sell = stats["accounts"]["1500000"]["pullback"]["trades"]
    assert buy["date"] == str(panel.index[31].date()) and sell["date"] == str(panel.index[46].date())
    assert buy["shares"] == 200
    panel.loc[panel.index[46], "A"] = np.nan
    missing = co.study(cfg, raw, panel, closes)["quarter"]
    assert missing["missing"] == 1
    assert missing["matched"]["immediate"]["n"] == missing["matched"]["wait"]["n"] == 1
    assert missing["accounts"]["1500000"]["pullback"]["trades"][0] == buy


def test_no_outcome_filter_in_portfolio(cfg, panel, raw):
    result = co.study(cfg, raw, panel.iloc[:35], panel.iloc[:35])["quarter"]
    assert result["pending"] == 2
    assert result["matched"]["wait"]["mean_excess"] is None
    assert result["accounts"]["3000000"]["wait"]["positions"] == 2


def test_annual_is_separate(cfg, panel, raw):
    raw.loc[0, "kind"] = "annual"
    result = co.study(cfg, raw, panel, panel)
    assert result["quarter"]["events"] == 1 and "annual" not in result


def test_themes_need_both_conditions(panel):
    names = co.THEMES["AI"]
    t = panel.copy()
    day = panel.index[24]
    panel.loc[day, names[:3]] = 1100
    assert not co.theme_signal(panel.iloc[:25], t, names, "1306")["active"]
    t.loc[panel.index[20:25], names[:3]] = 1500
    sig = co.theme_signal(panel.iloc[:25], t, names, "1306")
    assert sig == {"breadth": 3, "turnover_ratio": 1.5, "active": True}
    panel.loc[day, names[0]] = 900
    assert not co.theme_signal(panel.iloc[:25], t, names, "1306")["active"]
    t.loc[day, names[-1]] = np.nan
    assert co.theme_signal(panel.iloc[:25], t, names, "1306") is None


def test_asof_themes_and_five_offsets(cfg, panel):
    t = panel.copy()
    names = co.THEMES["半導体"]
    panel.loc[panel.index[24], names] = 1140
    t.loc[panel.index[20:25], names] = 1200
    start, end = panel.index[24], panel.index[34]
    before = co.evaluate(cfg, panel, panel, start, end, turnover=t)
    group = before["themes"]["半導体"]
    assert group["active"]["n"] == 1 and group["active"]["net"] < 0
    assert group["active_by_offset"][0] == group["active"]
    assert group["rows"][0]["entry"] == str(panel.index[25].date())
    assert group["rows"][0]["exit"] == str(panel.index[30].date())
    panel.iloc[35:] = 1200
    t.iloc[35:] = 200
    assert co.evaluate(cfg, panel, panel, start, end, turnover=t) == before
    with pytest.raises(ValueError):
        co.themes(cfg, panel, panel, t, pd.Timestamp("2024-12-31"))
    with pytest.raises(ValueError):
        co.themes(cfg, panel, panel, t.drop(columns=names[0]), start)
