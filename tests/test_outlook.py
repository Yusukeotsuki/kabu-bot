"""相場観の記録の確認と採点。株価は作り物。"""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from kabu import outlook as o

JST = timezone(timedelta(hours=9))
GOOD = {"date": "2026-01-05", "decided_at": "2026-01-05T18:00:00+09:00", "p": {"up_5": .54, "up_20": .55, "drop8_20": .09},
        "up_reasons": [{"fact": "a", "source": "https://example.com"}], "down_reasons": [{"fact": "b", "source": "https://example.com"}],
        "why": "動かさなかった", "break_condition": "c", "missing": []}


def test_validate():
    assert o.validate(GOOD, "2026-01-05") == []
    for k, v in (("date", "2026-01-06"), ("p", {"up_5": .5}), ("p", {"up_5": 1.0, "up_20": .5, "drop8_20": .1}), ("p", {"up_5": .5, "up_20": .95, "drop8_20": .2}),
                 ("down_reasons", []), ("up_reasons", [{"fact": "a"}]), ("why", ""), ("missing", None), ("decided_at", "2026-01-05T18:00:00")):
        d = copy.deepcopy(GOOD)
        d[k] = v
        assert o.validate(d, "2026-01-05"), k


def series(n=60):
    return pd.Series(np.r_[np.full(30, 100.), np.full(n - 30, 90.)], pd.bdate_range("2026-01-05", periods=n))


def test_outcomes_use_only_the_named_days():
    c = series()
    first = str(c.index[0].date())
    assert o.outcomes(c, first) == {"up_5": 0, "up_20": 0, "drop8_20": 0}                 # 同じ値段は「上」ではない
    assert o.outcomes(c, str(c.index[12].date())) == {"up_5": 0, "up_20": 0, "drop8_20": 1}
    assert o.outcomes(c, str(c.index[45].date()))["up_20"] is None
    assert set(o.outcomes(c, "2026-01-10").values()) == {None}                            # 土曜


def test_late_records_are_left_out(tmp_path):
    c = series()
    for i in range(3):
        d = {**GOOD, "date": str(c.index[i].date())}
        (tmp_path / f"{d['date']}.json").write_text(json.dumps(d), encoding="utf-8")
    late = str(c.index[1].date())
    when = lambda p: datetime.fromisoformat(p.stem).replace(tzinfo=JST) + timedelta(hours=34 if p.stem == late else 18)
    T, bad = o.collect(tmp_path, c, when)
    assert len(T) == 2 and len(bad) == 1 and late in bad[0]
    assert "240日たまるまで" in o.markdown(T, bad, "x")


def test_score_rewards_real_skill_only():
    g = np.random.default_rng(0)
    y = g.random(480) < .55
    days = pd.bdate_range("2026-01-05", periods=480)
    def table(p):
        return pd.DataFrame({"date": days, **{f"p_{k}": p for k in o.ASKS}, **{f"y_{k}": y.astype(int) for k in o.ASKS}})
    same = o.score(table(np.full(480, .55)))["up_20"]
    assert same["gain"] == pytest.approx(0) and same["t"] is None
    seer = o.score(table(np.where(y, .7, .4)))["up_20"]
    assert seer["gain"] > .2 and seer["t"] > 2 and seer["auc"] == 1
    loud = o.score(table(np.where(g.random(480) < .5, .9, .1)))["up_20"]
    assert loud["gain"] < 0
    assert o.score(pd.DataFrame())["up_5"] == {"n": 0}
