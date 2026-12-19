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


# ---- 以下は Claude が op-v2 で足した試験（2026-12-19。架空データ） ----

C = (9990 / 10010) ** 2
ACTUAL = [dict(code=k, fy_end="2027-03-31", op=op, kind="initial", **source(END)) for k, op in zip("ABC", [100, 110, 120])]


def forecast_only(packet):
    """推定株価の入力を省いた記録（利益の予測だけ）。"""
    for x in packet["stocks"].values():
        for k in (*v.VALUATION_KEYS, "multiple_basis"):
            x.pop(k)
        for k in ("quote", "multiple"):
            x["sources"].pop(k)
        x.update(ytd=60, prior_ytd=45)                       # 機械的な予測：60 × 90 ÷ 45 = 120
    return packet


def test_forecast_only_record_is_scored_without_valuation(tmp_path, packet, market):
    values = v.record(tmp_path, forecast_only(packet), "ABC", NOW)
    assert values["A"] == {"naive": 120}
    r = v.score(tmp_path, ACTUAL, market, market, END)
    assert r["n"] == 3 and r["actual_count"] == 3 and r["rank_days"] == 0
    assert r["days"][0]["stocks"]["A"]["valuation"] is None
    assert r["paired"]["company"]["model_wape"] == 0 and r["paired"]["company"]["rank_days"] == 0
    assert r["days"][0]["stocks"]["C"]["net"] == pytest.approx(1.1 * C - 1)      # 値動きの採点は、推定株価がなくても出る


def test_partial_valuation_inputs_are_rejected(tmp_path, packet):
    del packet["stocks"]["A"]["multiple"]
    with pytest.raises(ValueError):
        v.record(tmp_path, packet, "ABC", NOW)
    assert not list(tmp_path.iterdir())


def test_naive_reference_is_computed_by_a_fixed_formula(tmp_path, packet, market):
    assert v.naive(dict(ytd=60, prior_ytd=45, prior=90)) == 120
    assert v.naive(dict(ytd=60, prior_ytd=0, prior=90)) is None and v.naive(dict(ytd=-5, prior_ytd=45, prior=90)) is None
    assert v.naive(dict(ytd=60, prior=90)) is None
    v.record(tmp_path, forecast_only(packet), "ABC", NOW)
    x = v.score(tmp_path, ACTUAL, market, market, END)["paired"]["naive"]
    assert x["n"] == 3 and x["model_wape"] == 0 and x["ref_wape"] == pytest.approx((20 + 10 + 0) / 330)
    assert x["ref_median_ape"] == pytest.approx(10 / 110)


def test_direction_hits_median_error_and_bias(tmp_path, packet, market):
    v.record(tmp_path, packet, "ABC", NOW)
    r = v.score(tmp_path, ACTUAL, market, market, END)
    x = r["paired"]["company"]
    # A：自分 100 < 会社 120、実績 100 < 120 → 当たり。B：自分 = 会社 → 数えない。C：自分 120 > 会社 100、実績 120 > 100 → 当たり
    assert (x["direction_n"], x["direction_hits"], x["direction_rate"]) == (2, 2, 1.0)
    assert x["direction_p"] == pytest.approx(0.25)                      # でたらめでも2回とも当たる確率
    assert x["model_median_ape"] == 0 and x["ref_median_ape"] == pytest.approx(20 / 120)
    assert r["bias"] == 0 and r["coverage_target"] == 0.8
    wrong = [dict(a, op=op) for a, op in zip(ACTUAL, [130, 110, 90])]   # 実績が、自分の向きと逆
    y = v.score(tmp_path, wrong, market, market, END)
    assert y["paired"]["company"]["direction_hits"] == 0
    assert y["bias"] == pytest.approx(((100 - 130) / 130 + 0 + (120 - 90) / 90) / 3)
    assert v.binom_p(59, 100) < 0.05 < v.binom_p(58, 100)               # 100社なら、59社以上で片側5%


def test_upside_groups_use_no_multiple(tmp_path, packet, market):
    v.record(tmp_path, forecast_only(packet), "ABC", NOW)
    r = v.score(tmp_path, [], market, market, END)
    day = r["days"][0]
    assert day["stocks"]["C"]["upside"] == pytest.approx(0.2) and day["stocks"]["B"]["upside"] == 0
    assert day["up_vs_equal"] == pytest.approx(0.1 * C) and day["down_vs_equal"] == pytest.approx(-0.1 * C)
    assert r["upside"]["days"] == 1 and r["upside"]["mean_up_minus_down"] == pytest.approx(0.2 * C)
    assert r["upside"]["t"] is None                                     # 1日では、t値を出さない


def test_public_records_keep_consensus_out_and_need_an_on_time_commit(tmp_path, packet, market, monkeypatch):
    with pytest.raises(ValueError):                                     # B と C にコンセンサスの数字がある
        v.record(tmp_path, packet, "ABC", NOW, public=True)
    for x in packet["stocks"].values():
        x["consensus"] = None
    v.record(tmp_path, packet, "ABC", NOW, public=True)
    limit = datetime(2026, 5, 2, 9, tzinfo=v.JST)
    ok = v.score(tmp_path, ACTUAL, market, market, END, committed=lambda p: limit - timedelta(minutes=1))
    assert ok["n"] == 3 and ok["price_days"]["scored"] == 1
    late = v.score(tmp_path, ACTUAL, market, market, END, committed=lambda p: limit)
    assert late["n"] == 0 and late["price_days"]["late"] == 1 and late["paired"]["company"]["n"] == 0
    unknown = v.score(tmp_path, ACTUAL, market, market, END, committed=lambda p: None)
    assert unknown["n"] == 0 and unknown["price_days"]["unverified"] == 1
    monkeypatch.chdir(tmp_path)
    (tmp_path / v.PUBLIC_ROOT / "op-v2" / "forecasts").mkdir(parents=True)
    (tmp_path / "work").mkdir()
    assert v.destination(v.PUBLIC_ROOT / "op-v2" / "forecasts")[1] is True
    assert v.destination("work/op")[1] is False
    with pytest.raises(ValueError):
        v.destination("decisions")                                      # ほかの場所には書けない


def test_sample_is_fixed_by_seed_and_day_not_by_order():
    codes = [str(1000 + i) for i in range(50)]
    a = v.sample(codes, "s1", "2027-02-01", 10)
    assert a == v.sample(list(reversed(codes)), "s1", "2027-02-01", 10) and len(set(a)) == 10
    assert a != v.sample(codes, "s2", "2027-02-01", 10) and a != v.sample(codes, "s1", "2027-02-02", 10)


def test_one_missing_stock_among_many_does_not_drop_the_day(tmp_path):
    """対象が多いとき、1社の価格が欠けても、その日のほかの銘柄は採点する（欠けた銘柄だけ外す）。"""
    codes = [f"S{i:02d}" for i in range(20)]
    stocks = {c: dict(fy_end="2027-03-31", driver="数量", counter="納期", bear=50, base=100, bull=150, company=90 if c != "S01" else 110,
                      consensus=None, prior=None, sources={k: source(NOW) for k in ("financials", "company")}) for c in codes[:3]}
    v.record(tmp_path, dict(day="2026-05-01", model="test", protocol="v2", stocks=stocks), codes, NOW)
    m = pd.DataFrame(100., index=pd.bdate_range("2026-05-01", periods=65), columns=[*codes, "1306"])
    m.iloc[61, 0] = float("nan")                                        # S00 の売る日の価格がない（20社中1社）
    r = v.score(tmp_path, [], m, m, END)
    day = r["days"][0]
    assert day["status"] == "scored" and "net" not in day["stocks"]["S00"] and "net" in day["stocks"]["S01"]
    m.iloc[61, 1:4] = float("nan")                                      # 20社中4社が欠ける → その日は採点しない
    assert v.score(tmp_path, [], m, m, END)["price_days"]["missing"] == 1
