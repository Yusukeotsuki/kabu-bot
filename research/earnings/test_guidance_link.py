"""合成データだけ。実在の会社の成績ではない。"""
import numpy as np
import pandas as pd
import pytest

from kabu import fundamentals
from research.earnings import guidance_link as g


def make(effect=0.0, seed=0, n=60):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-06-01", "2026-12-01")
    codes = [str(2000 + i) for i in range(n)]
    ret = pd.DataFrame(rng.normal(0, 0.01, (len(days), n)), index=days, columns=codes)
    rec = []
    for y in (2025, 2026):
        up = rng.normal(0.05, 0.08, n)
        for i, c in enumerate(codes):
            d = days[days.searchsorted(pd.Timestamp(y, 1, 28)) + i % 8]
            base = dict(Code=c + "0", DiscTime="15:30", CurFYEn=f"{y}-03-31")
            rec.append(dict(base, DiscDate=str(d.date()), DiscNo=f"{y}{i}a", DocType="3QFinancialStatements_Consolidated_JP", CurPerType="3Q",
                            CurPerEn=f"{y - 1}-12-31", OP=str(75 * (1 + up[i])), FOP="100"))
            rec.append(dict(base, DiscDate=f"{y}-05-12", DiscNo=f"{y}{i}b", DocType="FYFinancialStatements_Consolidated_JP", CurPerType="FY",
                            CurPerEn=f"{y}-03-31", OP=str(100 * (1 + up[i])), NxFOP="100", NxtFYEn=f"{y + 1}-03-31"))
            at = days.searchsorted(d) + 2
            ret.iloc[at:at + 50, i] += effect * (up[i] - 0.05) / 50
    return fundamentals.to_frame(rec), 1000 * np.exp(ret.cumsum()), codes


def test_effect_is_found_and_absent():
    f, px, codes = make(3.0)
    r = g.run(f, px, codes, 0.002)
    assert set(r["seasons"]) == {2025, 2026}
    for s in r["seasons"].values():
        m = s["out"]["60営業日"]
        assert s["n"] == 60 and m["progress"]["spread"] > 0.1 and m["oracle"]["t"] > 2
    assert r["seasons"][2025]["out"]["60営業日"]["pace"] is None        # 前年の数字がない
    assert r["seasons"][2026]["out"]["60営業日"]["pace"]["n"] == 60
    f, px, codes = make(0.0)
    assert abs(g.run(f, px, codes, 0.002)["seasons"][2026]["out"]["60営業日"]["progress"]["spread"]) < 0.1


def test_real_signals_ignore_the_future():
    f, px, codes = make(1.0)
    late = f["CurPerType"].eq("FY") & f["disc"].dt.year.eq(2026)
    changed = f.copy()
    changed.loc[late, "OP"] = 1.0
    a, b = g.table(f, codes), g.table(changed, codes)
    pd.testing.assert_frame_equal(a[["progress", "pace"]], b[["progress", "pace"]])
    assert not a["oracle"].equals(b["oracle"])                          # 神様の予測だけが先読みする


def test_entry_is_the_day_after():
    f, px, codes = make()
    rows = g.table(f, codes)
    want = g.excess(rows, px, codes, 60)
    for i in (0, 25, 70):                                              # その会社の開示日の値だけを変えても、その会社の結果は同じ
        moved = px.copy()
        moved.loc[moved.index == rows.loc[i, "disc"], rows.loc[i, "code"]] *= 5
        assert abs(g.excess(rows.loc[[i]], moved, codes, 60)[i] - want[i]) < 1e-12


def test_report_has_no_codes():
    f, px, codes = make()
    text = g.to_markdown(g.run(f, px, codes, 0.002))
    assert "判定" in text and not any(c in text for c in codes if c not in ("2025", "2026"))


def test_calibration_uses_the_earlier_season_to_test_the_later_one():
    rows = pd.DataFrame([dict(season=y, company=100., actual=a, pace=.0) for y, xs in {2025: (90, 110, 120), 2026: (100, 110, 130)}.items() for a in xs])
    c = g.calibrate(rows)
    assert c["factor"] == pytest.approx(1.1) and c["seasons"][2025]["up"] == 2 and c["seasons"][2026]["moved"] == 2
    t = c["test"]
    assert t["season"] == 2026 and t["factor"] == pytest.approx(1.1)
    assert t["methods"]["一律の補正"]["median"] == pytest.approx(.1) and t["methods"]["一律の補正"]["wins"] == 2
    assert "1.1" in g.calibration_text(c)
