"""決算研究005。通期営業利益の誤差と同日の割安度順位を分けて測る。"""
import argparse
import math
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit

import pandas as pd

from kabu import data
from kabu.runner import load_config, settled_cutoff
from .common import JST, check_time, clean_prices, digest, encode, local_path, nonempty, read, require

HORIZON = 60
INDEX = "1306"
REFERENCES = ("company", "consensus", "prior")
VERSION = "op-v1"


def number(v):
    require(type(v) in (float, int) and math.isfinite(v), "有限の数値が必要です")
    return v


def source(s, cutoff):
    published, seen = [datetime.fromisoformat(s[k]) for k in ("published_at", "observed_at")]
    u = urlsplit(s["url"])
    require(u.scheme == "https" and u.hostname and published.tzinfo and seen.tzinfo
            and published <= seen <= cutoff, "出典・発表時刻・確認時刻を確認してください")
    return published


def valuation(x):
    """営業利益と純負債等は百万円、株数は百万株、価格は円。"""
    px, shares, multiple = [number(x[k]) for k in ("close", "shares", "multiple")]
    bridge = number(x["net_claims"])
    require(min(px, shares, multiple) > 0, "株価・株数・倍率は正の値が必要です")
    low, base, high = [number(x[k]) for k in ("bear", "base", "bull")]
    require(0 < low <= base <= high, "営業黒字で弱気 ≤ 標準 ≤ 強気の対象に限定")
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


def record(folder, packet, universe, now):
    day = date.fromisoformat(packet["day"])
    require(packet["day"] == day.isoformat(), "日付は YYYY-MM-DD 形式")
    check_time(day, now)
    names = sorted(set(universe) - {INDEX})
    stocks = packet["stocks"]
    require(nonempty(packet["model"]) and nonempty(packet["protocol"]) and names
            and isinstance(stocks, dict) and stocks and set(stocks) <= set(names), "対象または版が不正です")
    values = {}
    for code, x in stocks.items():
        end = date.fromisoformat(x["fy_end"])
        require(end.isoformat() == x["fy_end"] and end > now.astimezone(JST).date(),
                "期末日を YYYY-MM-DD で指定し、期末前に記録してください")
        require(all(nonempty(x[k]) for k in ("driver", "counter", "multiple_basis")), "根拠と反証が必要です")
        refs = x["sources"]
        require(isinstance(refs, dict), "出典は辞書で指定してください")
        for key in ("financials", "quote", "multiple", *REFERENCES):
            if key in REFERENCES and x.get(key) is None:
                continue
            require(key in refs, f"{key} の出典が必要です")
        for s in refs.values():
            source(s, now)
        require(datetime.fromisoformat(refs["quote"]["published_at"]).astimezone(JST).date() == day,
                "判定日の終値が必要です")
        values[code] = valuation(x)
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
    if day not in cl.index:
        return "missing", None
    dates = cl.index[cl.index > day]
    if len(dates) <= HORIZON:
        return "pending", None
    prices = op.reindex(index=dates[[0, HORIZON]], columns=[INDEX, *names])
    if prices.isna().any().any():
        return "missing", None
    return "scored", prices.iloc[1] / prices.iloc[0] * (9990 / 10010)**2 - 1


def score(folder, actuals, opens, closes, now):
    require(opens.index.equals(closes.index) and closes.index.is_unique
            and closes.index.is_monotonic_increasing, "価格日付を確認してください")
    op, cl, _ = clean_prices(opens, closes.loc[:settled_cutoff(now)])
    results = first_results(actuals, now)
    paired_ranks = {k: [] for k in REFERENCES}
    days, comparisons, seen = [], {k: [] for k in REFERENCES}, set()
    versions = set()
    for path in sorted(folder.glob("*.json")):
        body = read(path)
        checksum = body.pop("checksum")
        require(digest(body) == checksum and body["version"] == VERSION, "記録の変更または版の違い")
        p, names = body["packet"], body["universe"]
        recorded = datetime.fromisoformat(body["recorded_at"])
        require(recorded <= now and p["day"] == path.stem, "記録時刻またはファイル名が不正です")
        check_time(p["day"], recorded)
        versions.add((p["model"], p["protocol"], tuple(names)))
        require(len(versions) == 1, "モデル・条件・銘柄集合が違う場合はフォルダを分けてください")
        status, ret = window(op, cl, pd.Timestamp(p["day"]), names)
        row = dict(day=p["day"], status=status, stocks={})
        days.append(row)
        for code, x in p["stocks"].items():
            key = code, x["fy_end"]
            require(key not in seen, "同じ銘柄・決算期の予測が重複しています")
            seen.add(key)
            item = {"valuation": valuation(x), "actual": results.get(key)}
            row["stocks"][code] = item
            if key in results:
                actual = results[key]
                error = abs(x["base"] - actual)
                item.update(abs_error=error, covered=x["bear"] <= actual <= x["bull"])
                for k in REFERENCES:
                    if x.get(k) is not None:
                        comparisons[k].append((error, abs(x[k] - actual), abs(actual)))
            if ret is not None:
                item.update(net=float(ret[code]), vs_equal=float(ret[code] - ret[names].mean()),
                            vs_index=float(ret[code] - ret[INDEX]))
        if ret is not None:
            pool = row["stocks"]
            row.update(equal=float(ret[names].mean()), index=float(ret[INDEX]))
            if len(pool) >= 3:
                gaps = pd.Series({k: v["valuation"]["base"]["gap"] for k, v in pool.items()})
                gains = ret.loc[gaps.index]
                if gaps.nunique() > 1 and gains.nunique() > 1:
                    row["rank_ic"] = float(gaps.rank().corr(gains.rank()))
                for k in REFERENCES:
                    ref = pd.Series({code: v["valuation"][k]["gap"] for code, v in pool.items()
                                     if k in v["valuation"]}, dtype=float)
                    ours, matched = gaps.loc[ref.index], gains.loc[ref.index]
                    if len(ref) >= 3 and min(ref.nunique(), ours.nunique(), matched.nunique()) > 1:
                        paired_ranks[k].append(float(ours.rank().corr(matched.rank())
                                                     - ref.rank().corr(matched.rank())))
    paired = {}
    for k, pairs in comparisons.items():
        total = sum(z for _, _, z in pairs)
        paired[k] = dict(n=len(pairs), rank_days=len(paired_ranks[k]),
                         mean_rank_lift=mean(paired_ranks[k]) if paired_ranks[k] else None,
                         model_wape=sum(x for x, _, _ in pairs)/total if total else None,
                         ref_wape=sum(y for _, y, _ in pairs)/total if total else None,
                         wins=sum(x < y for x, y, _ in pairs), ties=sum(x == y for x, y, _ in pairs))
    ic = [r["rank_ic"] for r in days if "rank_ic" in r]
    done = [s for r in days for s in r["stocks"].values() if s["actual"] is not None]
    return dict(n=len(seen), actual_count=len(done), pending_actual=len(seen)-len(done),
                coverage=mean(s["covered"] for s in done) if done else None,
                paired=paired, rank_days=len(ic), mean_rank_ic=mean(ic) if ic else None,
                price_days={k: sum(r["status"] == k for r in days) for k in ("pending", "missing", "scored")},
                days=days)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "score"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("work/op-v1"))
    parser.add_argument("--config", default="config.toml")
    args = parser.parse_args()
    folder = local_path(args.folder)
    cfg = load_config(args.config)["data"]
    payload = read(args.input)
    if args.action == "record":
        codes = data.load_universe(cfg["universe_file"]).code
        result = record(folder, payload, codes, datetime.now(JST))
    else:
        o, c, _ = data.load_cache(cfg["cache_dir"])
        result = score(folder, payload, o, c, datetime.now(JST))
    print(encode(result))


if __name__ == "__main__":
    main()
