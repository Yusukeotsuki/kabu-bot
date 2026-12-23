"""決算研究005。通期営業利益の誤差と同日の割安度順位を分けて測る。

2026-12-19 Claude が op-v2 に改めた（議論005、F-026）。Codex の op-v1 からの変更：
- 記録を、公開リポジトリの research/earnings/records/ にも置ける（コミットの時刻で、いつ書いたかを確かめる）。
  そこにはコンセンサスの数字を入れない。
- 推定株価の入力（close・shares・net_claims・multiple）は任意。利益の予測だけでも記録・採点できる。
- 比べる相手に、資料を読まなくても作れる機械的な予測 naive（累計の進み具合を前年と同じ割合で伸ばす）を足した。
- 採点に、向きの的中、誤差の割合の中央値、符号つきの誤差、上振れの見込みと値動きの関係を足した。

2026-12-23 Claude が、記録0件のうちに改めた（議論005 の Codex の回答、F-035、F-038）。決まりは records/op-v2/README.md。
- 比べる相手に、一律の補正 flat（会社予想 × 固定の係数）と、「毎回、会社予想を上回る」と答える相手を足した。向きの50%の基準はやめた。
- 主な判定は、同じ会社どうしで誤差が小さかった回数（judge）。合格・上乗せなし・保留の3つに分ける。
- 推定株価を入れない記録は、決算の発表から7日以内ならいつでも書ける。使ってよい資料は、発表の日までに出たものだけ。
"""
import argparse
import hashlib
import math
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import mean, median, stdev
from urllib.parse import urlsplit

import pandas as pd

from kabu import data
from kabu.runner import load_config, settled_cutoff
from .common import JST, check_time, clean_prices, digest, encode, local_path, nonempty, read, require

HORIZON = 60
INDEX = "1306"
REFERENCES = ("company", "consensus", "prior")      # 入力する比較先
COMPARED = (*REFERENCES, "flat", "naive")            # 採点する比較先（flat と naive は入力から計算する）
RIVALS = ("company", "flat", "naive")                # 判定で、3つとも勝たなければならない相手
FLAT_FACTOR = 1.02                                   # 一律の補正の係数。決め方は README、計算は guidance_link.calibrate
FORECAST_DAYS = 7                                    # 決算の発表から、予測を書いてよい日数（暦の日）
CLOSE_DAYS = 91                                      # 期末からこの日数がたてば、実績の出ない会社があっても判定する
MIN_TARGETS = 0.8                                    # 対象の会社のうち、この割合を予測していなければ、判定しない（選り好みを防ぐ）
ALPHA = 0.05
VALUATION_KEYS = ("close", "shares", "net_claims", "multiple")
VERSION = "op-v2"
MIN_PRICED = 0.9                                     # 両端の価格がある銘柄がこの割合を下回る日は、値動きを採点しない
COVERAGE_TARGET = 0.8                                # 弱気〜強気は「実績が8割の確率で入るつもりの幅」
PUBLIC_ROOT = Path("research/earnings/records")      # 公開の置き場（リポジトリにコミットする）


def number(v):
    require(type(v) in (float, int) and math.isfinite(v), "有限の数値が必要です")
    return v


def source(s, cutoff):
    published, seen = [datetime.fromisoformat(s[k]) for k in ("published_at", "observed_at")]
    u = urlsplit(s["url"])
    require(u.scheme == "https" and u.hostname and published.tzinfo and seen.tzinfo
            and published <= seen <= cutoff, "出典・発表時刻・確認時刻を確認してください")
    return published


def forecast(x):
    low, base, high = [number(x[k]) for k in ("bear", "base", "bull")]
    require(0 < low <= base <= high, "営業黒字で弱気 ≤ 標準 ≤ 強気の対象に限定")
    return low, base, high


def has_valuation(x):
    """推定株価の入力があるか。4つそろっているか、1つもないかのどちらか。"""
    given = [k for k in VALUATION_KEYS if x.get(k) is not None]
    require(len(given) in (0, len(VALUATION_KEYS)), "推定株価の入力（close・shares・net_claims・multiple）は、4つそろえるか、すべて省く")
    return bool(given)


def naive(x):
    """資料を読まなくても作れる通期の予測：今期の累計 × 前期の通期 ÷ 前年同期の累計。作れなければ None。

    ytd（今期の累計の営業利益）、prior_ytd（前年同期の累計）、prior（前期の通期実績）がすべて正のときだけ。式はここで固定する。
    """
    vals = [x.get(k) for k in ("ytd", "prior_ytd", "prior")]
    if any(v is None for v in vals):
        return None
    ytd, prior_ytd, prior = [number(v) for v in vals]
    if min(ytd, prior_ytd, prior) <= 0:
        return None
    return ytd * prior / prior_ytd


def references(x):
    """比較先 → 営業利益の予測（なければ None）。"""
    out = {k: x.get(k) for k in REFERENCES}
    out["flat"] = x["company"] * FLAT_FACTOR if x.get("company") is not None and x["company"] > 0 else None
    out["naive"] = naive(x)
    return out


def check_window(day, now, stocks):
    """記録してよい時刻か。推定株価（判定日の終値を使う）があれば16時〜翌朝9時。なければ、その日のうちで、発表から7日以内。"""
    if any(has_valuation(x) for x in stocks.values()):
        check_time(day, now)
        return
    require(now.astimezone(JST).date() == pd.Timestamp(day).date(), "判定日と、記録した日が違います")
    for x in stocks.values():
        out = datetime.fromisoformat(x["sources"]["financials"]["published_at"]).astimezone(JST).date()
        require(now.astimezone(JST).date() <= out + timedelta(days=FORECAST_DAYS), "決算の発表から7日を過ぎています")
        require(all(datetime.fromisoformat(s["published_at"]).astimezone(JST).date() <= out for s in x["sources"].values()),
                "発表の日より後に出た資料は使えません")


def sample(codes, seed, day, limit):
    """予測する会社を、結果と関係のない決め方で選ぶ（議論004の決め方）。sha256("v1|種|日付|コード") の小さい順に limit 社。"""
    key = lambda code: hashlib.sha256(f"v1|{seed}|{day}|{code}".encode()).hexdigest()
    return sorted(codes, key=key)[:limit]


def valuation(x):
    """営業利益と純負債等は百万円、株数は百万株、価格は円。"""
    px, shares, multiple = [number(x[k]) for k in ("close", "shares", "multiple")]
    bridge = number(x["net_claims"])
    require(min(px, shares, multiple) > 0, "株価・株数・倍率は正の値が必要です")
    forecast(x)
    result = {"implied_op": (px * shares + bridge) / multiple}
    for k in ("bear", "base", "bull", *REFERENCES):
        if x.get(k) is None:
            continue
        op = number(x[k])
        if op <= 0:
            continue
        value = (op * multiple - bridge) / shares
        result[k] = {"price": max(value, 0), "gap": max(value, 0) / px - 1}
    return result


def record(folder, packet, universe, now, public=False):
    """public=True は、公開リポジトリに置く記録。コンセンサスの数字は入れられない。"""
    day = date.fromisoformat(packet["day"])
    require(packet["day"] == day.isoformat(), "日付は YYYY-MM-DD 形式")
    names = sorted(set(universe) - {INDEX})
    stocks = packet["stocks"]
    require(nonempty(packet["model"]) and nonempty(packet["protocol"]) and names
            and isinstance(stocks, dict) and stocks and set(stocks) <= set(names), "対象または版が不正です")
    require(all("financials" in x["sources"] for x in stocks.values()), "financials の出典が必要です")
    check_window(day, now, stocks)
    values = {}
    for code, x in stocks.items():
        end = date.fromisoformat(x["fy_end"])
        require(end.isoformat() == x["fy_end"] and end > now.astimezone(JST).date(),
                "期末日を YYYY-MM-DD で指定し、期末前に記録してください")
        priced = has_valuation(x)
        forecast(x)
        require(all(nonempty(x[k]) for k in ("driver", "counter")) and (not priced or nonempty(x.get("multiple_basis"))),
                "根拠と反証が必要です")
        require(not public or x.get("consensus") is None, "公開の置き場には、コンセンサスの数字を入れない（null にする）")
        for k in ("ytd", "prior_ytd"):
            if x.get(k) is not None:
                number(x[k])
        refs = x["sources"]
        require(isinstance(refs, dict), "出典は辞書で指定してください")
        needed = ["financials", *(k for k in REFERENCES if x.get(k) is not None), *(("quote", "multiple") if priced else ())]
        for key in needed:
            require(key in refs, f"{key} の出典が必要です")
        for s in refs.values():
            source(s, now)
        if priced:
            require(datetime.fromisoformat(refs["quote"]["published_at"]).astimezone(JST).date() == day,
                    "判定日の終値が必要です")
        values[code] = dict(valuation(x) if priced else {}, naive=naive(x))
    for old in folder.glob("*.json"):
        saved = read(old)
        require(saved["universe"] == names, "銘柄集合が異なる場合はフォルダを分けてください")
        prior = saved["packet"]
        require((prior["model"], prior["protocol"]) == (packet["model"], packet["protocol"]),
                "モデル・条件が異なる場合はフォルダを分けてください")
        for code in stocks.keys() & prior["stocks"].keys():
            require(stocks[code]["fy_end"] != prior["stocks"][code]["fy_end"],
                    "同じ銘柄・決算期の予測が重複しています")
    body = dict(version=VERSION, recorded_at=now.isoformat(), packet=packet, universe=names)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (day.isoformat() + ".json")
    with path.open("x", encoding="utf-8") as f:
        f.write(encode(dict(body, checksum=digest(body))) + "\n")
    return values


def first_results(actuals, now):
    results = {}
    for a in actuals:
        require(a["kind"] in ("initial", "correction"), "実績の版が不正です")
        if a["kind"] != "initial" or datetime.fromisoformat(a["observed_at"]) > now:
            continue
        published = source(a, now)
        key = a["code"], a["fy_end"]
        require(published.astimezone(JST).date() > date.fromisoformat(a["fy_end"])
                and key not in results, "初回実績が期末以前または重複しています")
        results[key] = number(a["op"])
    return results


def window(op, cl, day, names):
    if not len(cl) or day < cl.index[0]:
        return "missing", None
    dates = cl.index[cl.index > day]                 # 判定日が休みの日でも、次の営業日の始値から数える
    if len(dates) <= HORIZON:
        return "pending", None
    prices = op.reindex(index=dates[[0, HORIZON]], columns=[INDEX, *names])
    # 指数か、対象の1割超の銘柄で、両端の価格が欠けていれば、その日は採点しない。欠けた銘柄が1割以下なら、その銘柄だけを外す
    # （op-v2。1社の売買停止や値の異常で、その日の全銘柄が採点できなくなるのを避ける。全銘柄の平均は、価格のある銘柄で取る）
    if prices[INDEX].isna().any() or prices[names].notna().all().mean() < MIN_PRICED:
        return "missing", None
    return "scored", prices.iloc[1] / prices.iloc[0] * (9990 / 10010)**2 - 1


def tstat(xs):
    return mean(xs) / stdev(xs) * math.sqrt(len(xs)) if len(xs) >= 3 and stdev(xs) > 0 else None


def binom_p(hits, n):
    """でたらめ（50%）でも hits 回以上当たる確率（片側）。"""
    return sum(math.comb(n, k) for k in range(hits, n + 1)) / 2 ** n if n else None


def on_time(path, day, committed):
    """公開の記録が、判定日の翌日9時（日本時間）より前にコミットされたか。committed は、パス → コミットの時刻。"""
    when = committed(path)
    if when is None:
        return "unverified"
    limit = datetime.combine(date.fromisoformat(day) + timedelta(days=1), time(9), JST)
    return "ok" if when < limit else "late"


def direction(pairs):
    """会社予想より上か下かの当たり。「毎回、上」と答える相手と、同じ会社で比べる。

    2つの答えが分かれるのは、自分が「下」と答えた会社だけ。だから、その中で本当に下だった割合が半分を超えるかを見る。
    """
    calls = [(m, a) for _, _, _, m, a in pairs if m and a]       # 自分と比較先が同じ、実績と比較先が同じ、は数えない
    down = [a for m, a in calls if m < 0]
    ups, downs = [m for m, a in calls if a > 0], [m for m, a in calls if a < 0]
    return dict(direction_n=len(calls), direction_excluded=len(pairs) - len(calls), direction_hits=sum(m == a for m, a in calls),
                direction_rate=mean(m == a for m, a in calls) if calls else None, always_up_hits=len(ups),
                down_calls=len(down), down_hits=sum(a < 0 for a in down), down_p=binom_p(sum(a < 0 for a in down), len(down)),
                up_recall=mean(m > 0 for m in ups) if ups else None, down_recall=mean(m < 0 for m in downs) if downs else None)


def judge(r):
    """README の「判定」。記録の前に固定した決まりを、そのまま計算する。戻り値は (大きさの判定, 向きの判定, 理由)。"""
    if r["targets"] is not None and r["forecast_targets"] < MIN_TARGETS * r["targets"]:
        return "判定しない", "判定しない", [f"対象 {r['targets']} 社のうち、予測したのは {r['forecast_targets']} 社"]
    if not r["actual_count"] or not r["closed"]:
        return "実績待ち", "実績待ち", [f"実績が出ていない会社が {r['pending_actual']} 社"]
    why, states = [], []
    for k in RIVALS:
        x = r["paired"][k]
        n = x["n"] - x["ties"]
        better = n > 0 and 2 * x["wins"] > n and x["model_median_ape"] < x["ref_median_ape"]
        states.append("合格" if better and x["wins_p"] < ALPHA else "保留" if better else "上乗せなし")
        why.append(f"{k}：{states[-1]}（{x['wins']} / {n} 社で近い）")
    size = "上乗せなし" if "上乗せなし" in states else "保留" if "保留" in states else "合格"
    c = r["paired"]["company"]
    way = "上乗せなし" if 2 * c["down_hits"] <= c["down_calls"] else "合格" if c["down_p"] < ALPHA else "保留"
    why.append(f"向き：{way}（「下」と答えた {c['down_calls']} 社のうち、本当に下だったのは {c['down_hits']} 社）")
    return size, way, why


def score(folder, actuals, opens, closes, now, committed=None, targets=None):
    """committed を渡すと（公開の記録）、コミットの時刻が期限に間に合った記録だけを採点する。targets は、先に固定した対象の一覧。"""
    require(opens.index.equals(closes.index) and closes.index.is_unique
            and closes.index.is_monotonic_increasing, "価格日付を確認してください")
    op, cl, _ = clean_prices(opens, closes.loc[:settled_cutoff(now)])
    results = first_results(actuals, now)
    paired_ranks = {k: [] for k in COMPARED}
    days, comparisons, seen = [], {k: [] for k in COMPARED}, set()
    versions, signed, upside_days, group_days = set(), [], [], {"up": [], "down": []}
    for path in sorted(folder.glob("*.json")):
        body = read(path)
        checksum = body.pop("checksum")
        require(digest(body) == checksum and body["version"] == VERSION, "記録の変更または版の違い")
        p, names = body["packet"], body["universe"]
        recorded = datetime.fromisoformat(body["recorded_at"])
        require(recorded <= now and p["day"] == path.stem, "記録時刻またはファイル名が不正です")
        check_window(p["day"], recorded, p["stocks"])
        versions.add((p["model"], p["protocol"], tuple(names)))
        require(len(versions) == 1, "モデル・条件・銘柄集合が違う場合はフォルダを分けてください")
        if committed is not None:
            timing = on_time(path, p["day"], committed)
            if timing != "ok":                       # 期限に間に合ったと確かめられない記録は、採点に入れない
                days.append(dict(day=p["day"], status=timing, stocks={}))
                continue
        status, ret = window(op, cl, pd.Timestamp(p["day"]), names)
        row = dict(day=p["day"], status=status, stocks={})
        days.append(row)
        for code, x in p["stocks"].items():
            key = code, x["fy_end"]
            require(key not in seen, "同じ銘柄・決算期の予測が重複しています")
            seen.add(key)
            refs = references(x)
            item = {"valuation": valuation(x) if has_valuation(x) else None, "actual": results.get(key), "naive": refs["naive"], "flat": refs["flat"]}
            if refs["company"] is not None and refs["company"] > 0:
                item["upside"] = x["base"] / refs["company"] - 1          # 上振れの見込み：自分の予測 ÷ 会社予想 − 1
            row["stocks"][code] = item
            if key in results:
                actual = results[key]
                error = abs(x["base"] - actual)
                item.update(abs_error=error, covered=x["bear"] <= actual <= x["bull"])
                if actual != 0:
                    signed.append((x["base"] - actual) / abs(actual))
                for k in COMPARED:
                    if refs[k] is not None:
                        # (自分の誤差, 比較先の誤差, 実績の大きさ, 自分は比較先より上か下か, 実績は比較先より上か下か)
                        comparisons[k].append((error, abs(refs[k] - actual), abs(actual),
                                               (x["base"] > refs[k]) - (x["base"] < refs[k]),
                                               (actual > refs[k]) - (actual < refs[k])))
            if ret is not None and pd.notna(ret[code]):
                item.update(net=float(ret[code]), vs_equal=float(ret[code] - ret[names].mean()),
                            vs_index=float(ret[code] - ret[INDEX]))
        if ret is not None:
            row.update(equal=float(ret[names].mean()), index=float(ret[INDEX]))
            # 上振れの見込みがプラスの銘柄と、マイナスの銘柄の、その後の値動き（全銘柄の平均との差）。倍率は使わない
            priced = [v for v in row["stocks"].values() if "vs_equal" in v]
            groups = {"up": [v["vs_equal"] for v in priced if v.get("upside", 0) > 0],
                      "down": [v["vs_equal"] for v in priced if v.get("upside", 0) < 0]}
            for g, vals in groups.items():
                if vals:
                    row[f"{g}_vs_equal"] = mean(vals)
                    group_days[g].append(mean(vals))
            if groups["up"] and groups["down"]:
                row["up_minus_down"] = mean(groups["up"]) - mean(groups["down"])
                upside_days.append(row["up_minus_down"])
            pool = {k: v for k, v in row["stocks"].items() if v["valuation"] is not None and "net" in v}
            if len(pool) >= 3:
                gaps = pd.Series({k: v["valuation"]["base"]["gap"] for k, v in pool.items()})
                gains = ret.loc[gaps.index]
                if gaps.nunique() > 1 and gains.nunique() > 1:
                    row["rank_ic"] = float(gaps.rank().corr(gains.rank()))
                for k in REFERENCES:                 # naive は推定株価に使わない（倍率を当てるのは、入力した比較先だけ）
                    ref = pd.Series({code: v["valuation"][k]["gap"] for code, v in pool.items()
                                     if k in v["valuation"]}, dtype=float)
                    ours, matched = gaps.loc[ref.index], gains.loc[ref.index]
                    if len(ref) >= 3 and min(ref.nunique(), ours.nunique(), matched.nunique()) > 1:
                        paired_ranks[k].append(float(ours.rank().corr(matched.rank())
                                                     - ref.rank().corr(matched.rank())))
    paired = {}
    for k, pairs in comparisons.items():
        total = sum(z for _, _, z, _, _ in pairs)
        ratios = [(x / z, y / z) for x, y, z, _, _ in pairs if z]
        wins, ties = sum(x < y for x, y, _, _, _ in pairs), sum(x == y for x, y, _, _, _ in pairs)
        paired[k] = dict(n=len(pairs), rank_days=len(paired_ranks[k]),
                         mean_rank_lift=mean(paired_ranks[k]) if paired_ranks[k] else None,
                         model_wape=sum(x for x, _, _, _, _ in pairs)/total if total else None,
                         ref_wape=sum(y for _, y, _, _, _ in pairs)/total if total else None,
                         model_median_ape=median(r[0] for r in ratios) if ratios else None,
                         ref_median_ape=median(r[1] for r in ratios) if ratios else None,
                         wins=wins, ties=ties, wins_p=binom_p(wins, len(pairs) - ties), **direction(pairs))
    ic = [r["rank_ic"] for r in days if "rank_ic" in r]
    done = [s for r in days for s in r["stocks"].values() if s["actual"] is not None]
    last = max((date.fromisoformat(end) for _, end in seen), default=None)
    done_codes = {c for c, _ in seen}
    return dict(n=len(seen), targets=None if targets is None else len(targets),
                forecast_targets=None if targets is None else len(done_codes & set(targets)),
                not_forecast=None if targets is None else sorted(set(targets) - done_codes),
                closed=bool(seen) and (len(done) == len(seen) or now.astimezone(JST).date() > last + timedelta(days=CLOSE_DAYS)),
                actual_count=len(done), pending_actual=len(seen)-len(done),
                coverage=mean(s["covered"] for s in done) if done else None, coverage_target=COVERAGE_TARGET,
                bias=mean(signed) if signed else None,
                paired=paired, rank_days=len(ic), mean_rank_ic=mean(ic) if ic else None,
                upside=dict(days=len(upside_days), mean_up_minus_down=mean(upside_days) if upside_days else None,
                            t=tstat(upside_days),
                            up=dict(days=len(group_days["up"]), mean_vs_equal=mean(group_days["up"]) if group_days["up"] else None),
                            down=dict(days=len(group_days["down"]), mean_vs_equal=mean(group_days["down"]) if group_days["down"] else None)),
                price_days={k: sum(r["status"] == k for r in days) for k in ("pending", "missing", "scored", "late", "unverified")},
                days=days)


def destination(path):
    """記録の置き場。手元だけの work/ の下か、公開の research/earnings/records/ の下。戻り値は (場所, 公開かどうか)。"""
    dest = Path(path).resolve()
    public = (Path.cwd() / PUBLIC_ROOT).resolve()
    if public in dest.parents and not (Path.cwd() / PUBLIC_ROOT).is_symlink():
        return dest, True
    return local_path(path), False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "score"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("work/op-v1"))
    parser.add_argument("--config", default="config.toml")
    args = parser.parse_args()
    folder, public = destination(args.folder)
    cfg = load_config(args.config)["data"]
    payload = read(args.input)
    if args.action == "record":
        codes = data.load_universe(cfg["universe_file"]).code
        result = record(folder, payload, codes, datetime.now(JST), public=public)
    else:
        from kabu.decisions import committed_at
        o, c, _ = data.load_cache(cfg["cache_dir"])
        result = score(folder, payload, o, c, datetime.now(JST), committed=committed_at if public else None)
    print(encode(result))


if __name__ == "__main__":
    main()
