"""反論役の記録の対象、確認、採点。株価も記録も作り物。"""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from kabu import dissent as d

JST = timezone(timedelta(hours=9))
DAY = "2026-01-05"


def item(code, p=.5):
    return {"code": code, "p_worse": p, "objections": [{"point": "a", "source": "https://example.com"}], "withdraw_if": "b"}


def doc(items, date=DAY):
    return {"date": date, "written_at": f"{date}T18:40:00+09:00", "separate_agent": True, "items": items}


def put(root, folder, body, date=DAY):
    (root / folder).mkdir(exist_ok=True)
    (root / folder / f"{date}.json").write_text(json.dumps(body), encoding="utf-8")


def test_targets_are_buys_then_top_of_rank(tmp_path):
    assert d.targets(tmp_path, DAY) == []
    put(tmp_path, "decisions", {"decisions": [{"code": "1", "action": "skip"}, {"code": "2", "action": "buy"}, {"code": "8", "action": "hold"}]})
    put(tmp_path, "decisions_tech", {"rank": ["3", "2", "4", "5"], "decisions": [{"code": "5", "action": "buy"}]})
    assert d.targets(tmp_path, DAY) == ["2", "5", "3", "4"]                     # 買い → 順位の上から3つ。重なりは1回
    put(tmp_path, "decisions", {"decisions": [{"code": str(i), "action": "buy"} for i in range(10, 18)]})
    assert len(d.targets(tmp_path, DAY)) == d.MAX_BUYS + d.TOP


def test_validate():
    good = doc([item("3", .52), item("2")])
    assert d.validate(good, DAY, ["3", "2"]) == []
    assert d.validate(good, DAY, ["2", "3"]) and d.validate(good, DAY, ["3"])   # 順番も、抜けも、余りも
    for k, v in (("date", "2026-01-06"), ("written_at", "2026-01-05T18:00:00"), ("separate_agent", False), ("items", None)):
        assert d.validate({**good, k: v}, DAY, ["3", "2"]), k
    for k, v in (("p_worse", 1), ("p_worse", True), ("p_worse", "0.5"), ("p_worse", .5), ("objections", []), ("objections", [{"point": "a"}]), ("withdraw_if", " ")):
        b = copy.deepcopy(good)
        b["items"][0][k] = v
        assert d.validate(b, DAY, ["3", "2"]), (k, v)


def prices(n=40):
    days = pd.bdate_range(DAY, periods=n)
    codes = [str(i) for i in range(1, 13)]
    o = pd.DataFrame(100., days, codes)
    c = o.copy()
    c["1"] = 100 + np.arange(n)                                                 # 1 だけ上がり、2 だけ下がる
    c["2"] = 100 - np.arange(n)
    return o, c, codes


def test_collect_uses_next_open_and_ignores_late_records(tmp_path):
    o, c, codes = prices()
    put(tmp_path, "decisions_tech", {"rank": ["1", "2", "3"], "decisions": []})
    put(tmp_path, "dissent", doc([item("1", .3), item("2", .8), item("3")]))
    on = lambda p: datetime(2026, 1, 5, 19, tzinfo=JST)
    T, bad = d.collect(tmp_path, o, c, codes, on)
    assert not bad and list(T.code) == ["1", "2", "3"]
    r = T.set_index("code")
    assert np.isclose(r.e5["1"], .05) and np.isclose(r.e20["1"], .20) and np.isclose(r.e20["2"], -.20)   # 翌営業日の始値100 → 20営業日目の終値
    c2 = c.copy()
    c2.iloc[21:] = 1.                                                           # 答えの日より後を変えても、変わらない
    assert np.isclose(d.collect(tmp_path, o, c2, codes, on)[0].set_index("code").e20["1"], .20)
    assert d.collect(tmp_path, o.iloc[:20], c.iloc[:20], codes, on)[0].e20.isna().all()                 # まだ20営業日たっていない
    T, bad = d.collect(tmp_path, o, c, codes, lambda p: datetime(2026, 1, 6, 9, 1, tzinfo=JST))
    assert not len(T) and len(bad) == 1


def test_score_and_markdown():
    rng, rows = np.random.default_rng(0), []
    for day in pd.bdate_range(DAY, periods=80):
        for p in (.3, .5, .8):
            e = -(p - .5) * .1 + rng.normal(0, .01)
            rows.append({"date": day, "code": "1", "p": p, "e5": e, "e20": e})
    T = pd.DataFrame(rows)
    s = d.score(T)[20]
    assert s["n"] == 240 and s["days"] == 80 and s["blocks"] == 4 and s["gap"] < -.04 and s["t"] < -2 and s["order"] < -.8 and s["strong"] < s["weak"]
    same = T.assign(p=.5)
    assert d.score(same)[20]["gap"] is None                                    # 全部同じ確率の日は、比べられない
    for x in (T, same, T.iloc[:0], T.iloc[:1], T.assign(e20=None)):
        assert "言わない" in d.markdown(x, [], "2026-05-01")
