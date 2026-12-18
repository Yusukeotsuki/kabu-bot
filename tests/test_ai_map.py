"""AIの進歩の影響の地図（kabu/ai_map.py）の確認。株価と出来事は作り物。"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kabu import ai_map
from kabu.decisions import JST

ROOT = Path(__file__).resolve().parents[1]


def table():
    rows = {"R2": (2, 0, 0, 0), "R1": (1, 0, 0, 0), "C2": (0, 2, 0, 0), "KP": (0, 0, 0, 1), "KM": (0, 0, 0, -1)}
    rows.update({f"Z{i}": (0, 0, 0, 0) for i in range(15)})
    return pd.DataFrame.from_dict(rows, orient="index", columns=list("PCDK"))


def prices(jump=None, n=120):
    """毎日同じ値の始値。jump = {銘柄: (何日目から, 倍率)} で段差を付ける。"""
    idx = pd.bdate_range("2026-06-01", periods=n)
    opens = pd.DataFrame(1000.0, index=idx, columns=table().index)
    for code, (start, mult) in (jump or {}).items():
        opens.loc[idx[start]:, code] *= mult
    return opens


def event(tmp_path, date="2026-06-10", channels=None, name="x"):
    doc = {"date": date, "title": "見出し", "what": "作り物の出来事。", "channels": channels or {"P": 1},
           "sources": ["https://example.com/a"], "written_by": "test"}
    path = tmp_path / f"{date}-{name}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return {**doc, "file": path.name, "path": str(path)}


def at(text):
    return lambda path: datetime.fromisoformat(text).replace(tzinfo=JST)


def test_the_committed_map_matches_its_fingerprint_and_covers_the_universe():
    m = ai_map.load_map(ROOT / "ai_map")
    universe = pd.read_csv(ROOT / "universe.csv", dtype=str)["code"]
    assert set(universe) <= set(m.index) and len(m) == 144
    assert int((m["in_universe"] == 0).sum()) == 4               # 地図を固定した時点では対象の外だった4銘柄（その後、対象に足した。F-018）
    physical = universe[pd.read_csv(ROOT / "universe.csv", dtype=str)["theme"] == "フィジカルAI"]
    assert (m.loc[physical, "P"] > 0).all()                       # 持ち主が「フィジカルAI」とした銘柄は、すべて P に点がある
    assert m["reason"].str.len().gt(0).all()


def test_a_rewritten_map_is_refused(tmp_path):
    shutil.copy(ROOT / "ai_map" / "map_v1.csv", tmp_path / "map_v1.csv")
    text = (tmp_path / "map_v1.csv").read_text(encoding="utf-8")
    (tmp_path / "map_v1.csv").write_text(text.replace("6954,ファナック,2,", "6954,ファナック,1,"), encoding="utf-8")
    with pytest.raises(ValueError, match="書き直さず"):
        ai_map.load_map(tmp_path)


def test_event_records_are_checked(tmp_path):
    good = {"date": "2026-12-21", "title": "t", "what": "w", "channels": {"P": 1}, "sources": ["https://a"], "written_by": "c"}
    assert ai_map.validate_event(good, "2026-12-21-x") == []
    assert ai_map.validate_event({**good, "channels": {"P": 2}}, "2026-12-21-x")
    assert ai_map.validate_event({**good, "channels": {"Q": 1}}, "2026-12-21-x")
    assert ai_map.validate_event({**good, "sources": []}, "2026-12-21-x")
    assert ai_map.validate_event(good, "2026-12-22-x")              # ファイル名と日付が合わない
    (tmp_path / "2026-12-21-a.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "2026-12-21-b.json").write_text("{", encoding="utf-8")
    events, problems = ai_map.load_events(tmp_path)
    assert [e["file"] for e in events] == ["2026-12-21-a.json"] and len(problems) == 1


def test_scoring_buys_at_the_next_open_and_ignores_moves_before_it(tmp_path):
    ev = event(tmp_path)                                            # 2026-06-10（水）。買う時点は 06-11 の始値
    base = prices()
    i = base.index.get_loc(pd.Timestamp("2026-06-11"))
    early = ai_map.score_event(ev, table(), prices({"R2": (i, 1.5)}), at("2026-06-10T18:00"))       # 買う時点までに上がりきった
    assert early["entry"] == "2026-06-11" and early["horizons"]["5"]["pooled"]["mean"] == 0.0
    after = ai_map.score_event(ev, table(), prices({"R2": (i + 3, 1.2)}), at("2026-06-10T18:00"))   # 買ったあとに上がった
    h = after["horizons"]["5"]
    assert h["n_names"] == 20 and abs(h["universe_mean"] - 0.01) < 1e-12
    assert abs(h["channels"]["P"]["core"]["mean"] - 0.19) < 1e-12   # +20% から、全銘柄の平均 +1% を引く
    assert abs(h["channels"]["P"]["related"]["mean"] + 0.01) < 1e-12
    assert abs(h["pooled"]["mean"] - 0.09) < 1e-12 and h["pooled"]["n"] == 2
    assert set(after["horizons"]) == {"5", "20", "60"}


def test_direction_and_negative_scores_flip_the_sign(tmp_path):
    i = prices().index.get_loc(pd.Timestamp("2026-06-11"))
    opens = prices({"KM": (i + 2, 0.8)})                            # 「損をする側」が下がった
    good = ai_map.score_event(event(tmp_path, channels={"K": 1}), table(), opens, at("2026-06-10T18:00"))
    bad = ai_map.score_event(event(tmp_path, channels={"K": -1}, name="y"), table(), opens, at("2026-06-10T18:00"))
    g, b = good["horizons"]["5"]["channels"]["K"]["all"], bad["horizons"]["5"]["channels"]["K"]["all"]
    assert g["n"] == 2 and g["mean"] > 0 and abs(g["mean"] + b["mean"]) < 1e-12


def test_only_records_committed_before_the_next_open_count_as_live(tmp_path):
    a = event(tmp_path, "2026-06-10", name="a")
    b = event(tmp_path, "2026-06-10", name="b")
    c = event(tmp_path, str(prices().index[-1].date()), name="c")   # 次の営業日がまだない
    times = {a["path"]: "2026-06-11T08:59", b["path"]: "2026-06-11T09:00"}
    committed = lambda path: datetime.fromisoformat(times[str(path)]).replace(tzinfo=JST)
    res = ai_map.run(table(), [a, b, c], [], prices(), {"fetched_on": "作り物"}, committed)
    assert (res["n_live"], res["n_late"], res["n_pending"]) == (1, 1, 1)
    assert res["live"]["20"]["pooled"]["n_events"] == 1 and res["late"]["20"]["pooled"]["n_events"] == 1
    assert res["verdict"].startswith("まだ分からない")
    md = ai_map.to_markdown(res)
    assert "参考：あとから記録した出来事" in md and "証拠として数えない" in md


def test_verdict_follows_the_rules_fixed_in_advance():
    def live(n, mean, t):
        return {"20": {"pooled": {"n_events": n, "mean": mean, "t": t, "hit": 0.5}}}
    assert ai_map.verdict(live(19, 0.05, 5.0), 19).startswith("まだ分からない")
    assert ai_map.verdict(live(25, 0.05, 5.0), 25).startswith("見直しの段階")
    assert ai_map.verdict(live(30, -0.001, -0.2), 30).startswith("役に立たない")
    assert ai_map.verdict(live(30, 0.003, 3.0), 30).startswith("見直しの段階")     # コストより小さい差は、基準に届かない
    assert ai_map.verdict(live(30, 0.01, 1.5), 30).startswith("見直しの段階")
    assert ai_map.verdict(live(30, 0.01, 2.5), 30).startswith("役に立つと言える基準")
