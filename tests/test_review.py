"""合成データによる動作確認。運用成績には使わない。"""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from kabu import review
from kabu.runner import load_config, new_sim, run_dates
from kabu.strategies import MarketStrength, RelativeStrength

NOW = datetime(2026, 12, 17, 17, tzinfo=review.JST)
END = NOW + timedelta(days=14)
NAMES = {"A": "株A", "B": "株B", "C": "高額株"}
EVENTS = {"ir": {"fact": "テスト", "url": "https://example.org/ir", "observed_at": NOW.isoformat()}}


@pytest.fixture
def prices():
    days = pd.bdate_range(end=NOW.date(), periods=205)
    px = pd.DataFrame(
        {
            "1306": np.linspace(900, 1000, 205),
            "A": np.linspace(500, 1000, 205),
            "B": np.linspace(600, 1000, 205),
            "C": np.linspace(500, 9000, 205),
        },
        index=days,
    )
    later = pd.bdate_range(start="2026-12-18", periods=6)
    px = px.reindex(days.append(later)).ffill()
    px.loc[later[-1], ["A", "B"]] = [1100.0, 900.0]
    return px


@pytest.fixture
def cfg():
    config = load_config()
    config["account"]["initial_cash"] = 1_500_000
    return config


@pytest.fixture
def packet(cfg, prices):
    return review.brief(cfg, prices, NAMES, EVENTS, NOW)


@pytest.fixture
def answer(packet):
    return {
        "id": packet["id"],
        "model": "test",
        "p_up": 0.6,
        "outlook": "反発",
        "picks": {
            k: {"action": act, "p_beat": p, "reason": "理由", "invalidate": "反転", "sources": ["ir"]}
            for k, act, p in (("A", "buy", 0.7), ("B", "skip", 0.2))
        },
    }


def test_market_vs_control_and_missing(prices):
    st = MarketStrength(min_valid=2)
    p = prices.iloc[:-6].copy()
    u, b = p[list(NAMES)], p["1306"].copy()
    assert st.rank(u, b) == ["C", "A", "B"]
    b.iloc[-80:-78] = np.nan
    assert st.rank(u, b) == ["C", "A", "B"]
    b.iloc[-1] = 800
    assert st.rank(u, b) == []
    assert RelativeStrength().rank(u, b) == ["C", "A", "B"]
    b.iloc[-64] = np.nan
    assert st.rank(u, b) is None
    assert MarketStrength(min_valid=4).rank(u, p["1306"]) is None


def test_weekly_resume(cfg, prices):
    def advance(sim, dates):
        run_dates(sim, MarketStrength(), prices, prices, list(NAMES), "1306", dates)
        return sim

    dates = prices.index[-10:]
    full = advance(new_sim(cfg), dates)
    part = advance(new_sim(cfg), dates[:4])
    again = advance(new_sim(cfg, json.loads(json.dumps(part.state))), dates[4:])
    assert full.state == again.state
    assert full.state["trades"][0]["date"] == str(dates[1].date())


def test_brief_no_lookahead(cfg, prices, packet):
    assert [s["code"] for s in packet["candidates"]] == ["A", "B"]
    prices.iloc[-6:] = 1
    assert review.brief(cfg, prices, NAMES, EVENTS, NOW) == packet
    with pytest.raises(ValueError):
        review.brief(cfg, prices, NAMES, EVENTS, NOW - timedelta(minutes=1))
    with pytest.raises(ValueError):
        review.brief(cfg, prices, NAMES, {}, NOW + timedelta(hours=16))


@pytest.mark.parametrize(
    "bad",
    [
        "id",
        "model",
        "code",
        "omit",
        "action",
        "confidence",
        "nan",
        "sources",
        "no_news",
        "bear",
        "size",
        "p_up",
    ],
)
def test_fail_closed(packet, answer, bad):
    pick = answer["picks"]["A"]
    if bad == "id":
        answer["id"] = "other"
    elif bad == "model":
        answer["model"] = ""
    elif bad == "code":
        answer["picks"]["C"] = pick
    elif bad == "omit":
        del answer["picks"]["B"]
    elif bad == "action":
        pick["action"] = "short"
    elif bad == "confidence":
        pick["p_beat"] = True
    elif bad == "nan":
        pick["p_beat"] = float("nan")
    elif bad == "sources":
        pick["sources"] = ["unknown"]
    elif bad == "no_news":
        pick["sources"] = []
    elif bad == "bear":
        packet["market"]["regime"] = "mixed"
    elif bad == "size":
        pick["weight"] = 1
    else:
        answer["p_up"] = 0.5
    with pytest.raises(ValueError):
        review.validate(packet, answer)


def test_exclusive_and_tamper(tmp_path, prices, packet, answer):
    with pytest.raises(ValueError):
        review.record(tmp_path, packet, answer, NOW + timedelta(hours=16))
    with pytest.raises(ValueError):
        json.loads('{"A":1, "A":2}', object_pairs_hook=review.unique)
    path = review.record(tmp_path, packet, answer, NOW)
    with pytest.raises(FileExistsError):
        review.record(tmp_path, packet, answer, NOW)
    path.write_text(path.read_text().replace("buy", "skip"))
    with pytest.raises(ValueError):
        review.score(tmp_path, prices, prices, END)


def test_forward_windows(tmp_path, prices, packet, answer):
    review.record(tmp_path, packet, answer, NOW)
    early = review.score(tmp_path, prices, prices, NOW)
    assert early["scored"] == 0 and early["mean_ai_delta"] is None
    opens = prices.copy()
    opens.iloc[-1, opens.columns.get_loc("A")] = 1050
    result = review.score(tmp_path, opens, prices, END)
    row = result["rows"][0]
    assert row["entry"] == "2026-12-18" and row["exit"] == "2026-12-25"
    assert result["market_brier"] == pytest.approx(0.36)
    assert result["pick_brier"] == pytest.approx((0.09 + 0.04) / 2)
    assert row["baskets"]["ai"]["filled"] == ["A"]
    assert row["baskets"]["market"]["filled"] == ["A", "B"]
    expected = 200 * (1050 * 0.999**2 - 1000 * 1.001**2) / 1_500_000
    assert row["baskets"]["ai"]["return"] == pytest.approx(expected)
    assert result["mean_ai_delta"] > 0 and result["skipped"] == 1
    assert row["picks"]["B"]["net"] < -0.1
    opens.loc[opens.index[-1], "B"] = 1.0
    assert review.score(tmp_path, opens, prices, END)["rows"][0]["status"] == "suspect"
    opens.loc[opens.index[-1], "B"] = np.nan
    assert review.score(tmp_path, opens, prices, END)["rows"][0]["status"] == "missing"


def test_market_veto_is_not_ai_alpha(tmp_path, cfg, prices, answer):
    prices.loc[prices.index[-7], "1306"] = 900
    packet = review.brief(cfg, prices, NAMES, EVENTS, NOW)
    answer["id"] = packet["id"]
    with pytest.raises(ValueError):
        review.validate(packet, answer)
    answer["picks"]["A"]["action"] = "skip"
    review.record(tmp_path, packet, answer, NOW)
    result = review.score(tmp_path, prices, prices, END)
    assert result["scored"] == 1 and result["eligible"] == 0
    assert result["mean_ai_delta"] is None and result["pick_brier"] is not None
    assert result["rows"][0]["baskets"]["market"]["trades"] == 0


def test_agent_cli(tmp_path, cfg, prices, monkeypatch):
    import subprocess
    import sys

    from kabu import data

    cfg["data"]["cache_dir"] = str(tmp_path / "prices")
    cfg["data"]["universe_file"] = str(tmp_path / "universe.csv")
    pd.DataFrame(list(NAMES.items()), columns=["code", "name"]).to_csv(
        cfg["data"]["universe_file"], index=False
    )
    data.save_cache(cfg["data"]["cache_dir"], prices, prices, {})

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return NOW

    def fake(argv, **kwargs):
        assert argv == ["test agent"]
        packet = json.loads(kwargs["input"])
        picks = {
            x["code"]: {
                "action": "skip",
                "p_beat": 0.5,
                "reason": "不明",
                "invalidate": "新情報",
                "sources": [],
            }
            for x in packet["candidates"]
        }
        answer = {"id": packet["id"], "model": "test", "p_up": 0.5, "outlook": "不明", "picks": picks}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(answer))

    monkeypatch.setattr(review, "load_config", lambda path: cfg)
    monkeypatch.setattr(review, "datetime", Clock)
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(
        sys, "argv", ["review", "--folder", str(tmp_path), "run", "--agent", "test agent"]
    )
    review.main()
    assert review.score(tmp_path, prices, prices, END)["eligible"] == 0
    with pytest.raises(ValueError):
        review.main()


def test_cleaning_is_causal(prices):
    opens = prices.copy()
    changed = prices.copy()
    changed.iloc[-3:-1, 0] /= 10
    o, c, masked = review.clean_prices(opens, changed)
    assert len(masked) == 2 and c.iloc[-3:-1, 0].isna().all()
    assert c.iloc[-1, 0] == prices.iloc[-1, 0]
    assert o.equals(opens)
    _, prefix, _ = review.clean_prices(None, changed.iloc[:-2])
    pd.testing.assert_frame_equal(prefix, c.iloc[:-2])


def test_comparison_isolated(cfg, prices):
    from kabu.data import make_synthetic

    opens, closes = make_synthetic(list(NAMES), "1306", n_days=260)
    result = review.compare(cfg, opens, closes, NAMES, NOW)
    assert len(cfg["strategies"]) == 4 and len(result["strategies"]) == 6
    assert [r["name"] for r in result["strategies"][-2:]] == ["relative_strength", "market_strength"]
    assert review.minimum(122) == 98 and review.minimum(140) == 112
