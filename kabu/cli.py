"""コマンド。

  python -m kabu fetch       株価を取得して保存する
  python -m kabu backtest    過去データで全戦略を検証し、レポートを作る
  python -m kabu paper       日々の模擬売買を1回進め、レポートを作る
  python -m kabu demo        合成データで動作確認だけ行う（成績ではない）
  python -m kabu check-decisions 日付   Claude が書いた判断（decisions/日付.json）の形式を確かめる
  python -m kabu check-outlook 日付     Claude が書いた相場観（outlook/日付.json）の形式を確かめる
  python -m kabu dissent-targets 日付   その日に反論役が反対の理由を書く銘柄を出す
  python -m kabu check-dissent 日付     反論役の記録（dissent/日付.json）の形式を確かめる
  python -m kabu research    仮想通貨で検証した「勢い」のルールを、長い期間の株価で確かめる（口座には触れない）
  python -m kabu trigger-study   きっかけのあとに株価の動きが続くかを、2000年からの株価で確かめる（口座には触れない）
  python -m kabu lab-run     research/ の下の分析スクリプトを、実際の株価で動かす（分析の実験室。口座には触れない）
  python -m kabu ai-map      AIの進歩の影響の地図と、出来事の記録を確かめる（--score で採点。口座には触れない）
  python -m kabu factors     論文にもとづく銘柄選びの候補（配当利回りなど9つ）を、過去の株価と配当で確かめる（口座には触れない。--diagnose でデータの状態だけ）
  python -m kabu tsmom       時系列モメンタムを論文の形で、東証のETF（株・債券・金・原油・REIT）で確かめる（口座には触れない）
  python -m kabu screen      決算の数字で付けた点数が、その後の値動きと関係があるかを確かめる（口座には触れない）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import data
from .report import write_report
from .runner import load_config, run_backtest, run_paper, settled_cutoff


def _universe(cfg):
    uni = data.load_universe(cfg["data"]["universe_file"])
    return uni["code"].tolist(), dict(zip(uni["code"], uni["name"]))


def _fmt_pct(x):
    return "   -  " if x is None else f"{x * 100:+6.1f}%"


def _print_summary(result: dict) -> None:
    print(f"\n期間: {result['period'][0]} 〜 {result['period'][1]}   データ: {result['data_label']}")
    if result["is_synthetic"]:
        print("※ 合成データでの動作確認です。成績として読まないでください。")
    print(f"{'':<28}{'最終資産':>12}{'損益率':>9}{'年率':>9}{'最大下落':>9}{'売買':>6}")
    rows = result["strategies"] + [result["benchmark"]] + ([result["benchmark_equal"]] if result.get("benchmark_equal") else [])
    for r in rows:
        m = r["metrics"]
        label = r["label"][:14]
        print(f"{label:<{28 - len(label)}}{m['final_equity']:>12,}{_fmt_pct(m['total_return']):>9}"
              f"{_fmt_pct(m['cagr']):>9}{_fmt_pct(-m['max_drawdown']):>9}{m['n_trades']:>6}")


def cmd_fetch(cfg, args):
    codes, _ = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    all_codes = [bench] + [c for c in codes if c != bench]
    print(f"{len(all_codes)}銘柄の株価を取得します…")
    opens, closes, missing, volumes = data.fetch_yfinance(all_codes, cfg["data"]["start"], with_volume=True)
    if bench not in closes.columns:
        raise SystemExit(f"基準の {bench} を取得できませんでした。")
    meta = {"provider": "yfinance", "fetched_at": datetime.now().isoformat(timespec="seconds"),
            "start": str(closes.index[0].date()), "end": str(closes.index[-1].date()),
            "missing": missing}
    data.save_cache(cfg["data"]["cache_dir"], opens, closes, meta)
    data.save_volume(cfg["data"]["cache_dir"], volumes)
    if "claude_rebound" in cfg.get("accounts", {}):            # 急落の原因を分けるのに使う指数
        from . import rebound
        data.fetch_index(rebound.INDEX, cfg["data"]["start"], cfg["data"]["cache_dir"])
    print(f"保存しました: {meta['start']} 〜 {meta['end']}（{closes.shape[1]}銘柄）")
    if missing:
        print(f"取得できなかった銘柄: {', '.join(missing)}（universe.csv の見直し候補）")


def _load_real(cfg):
    opens, closes, meta = data.load_cache(cfg["data"]["cache_dir"])
    codes, names = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    opens, closes, issues = data.quality_filter(
        opens, closes, max_ratio=cfg["data"].get("max_daily_ratio", 1.6))
    if bench in issues["excluded"]:
        raise SystemExit(f"基準の {bench} の株価に、元に戻らない異常な動きがあります。データを確認してください。")
    universe = [c for c in codes if c in closes.columns and c != bench
                and c not in issues["excluded"]]
    for item in issues["masked"]:
        item["name"] = names.get(item["code"], "")
    issues["excluded"] = [{"code": c, "name": names.get(c, "")} for c in issues["excluded"]]
    issues["missing"] = meta.get("missing", [])
    label = f"Yahoo Finance（{meta['fetched_at'][:10]} 取得）"
    return opens, closes, universe, names, label, issues


def _print_issues(issues):
    for item in issues["masked"]:
        print(f"異常値として除外した日: {item['code']} {item['name']} {', '.join(item['days'])}")
    for item in issues["excluded"]:
        print(f"対象から外した銘柄（元に戻らない異常な動き）: {item['code']} {item['name']}")


def _finish(result, out_name, issues=None):
    if issues is not None:
        result["data_issues"] = issues
        _print_issues(issues)
    Path("reports").mkdir(exist_ok=True)
    (Path("reports") / f"{out_name}.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8")
    path = write_report(result, Path("reports") / f"{out_name}.html")
    _print_summary(result)
    print(f"\nレポート: {path}")


def cmd_backtest(cfg, args):
    opens, closes, universe, names, label, issues = _load_real(cfg)
    _finish(run_backtest(cfg, opens, closes, universe, names, label, False), "backtest", issues)


def cmd_paper(cfg, args):
    from . import decisions
    if not args.no_fetch:
        cmd_fetch(cfg, args)
    opens, closes, universe, names, label, issues = _load_real(cfg)
    uni = data.load_universe(cfg["data"]["universe_file"])
    themes = {c: t for c, t in zip(uni["code"], uni["theme"]) if t}
    volumes = data.load_volume(cfg["data"]["cache_dir"])
    result = run_paper(cfg, opens, closes, universe, names, label, volumes=volumes, themes=themes,
                       index=data.load_index(cfg["data"]["cache_dir"]))
    sig = result.pop("signals", None)
    tech = result.pop("signals_tech", None)
    reb, reb_md = result.pop("signals_rebound", None), result.pop("rebound_score_md", None)
    _finish(result, "paper", issues)
    if tech is not None:                                      # テクニカルの候補（Claude が夕方に読む）
        Path("signals_tech").mkdir(exist_ok=True)
        text = tech.pop("materials_md")
        (Path("signals_tech") / f"{tech['date']}.md").write_text(text, encoding="utf-8")
        (Path("signals_tech") / f"{tech['date']}.json").write_text(json.dumps(tech, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"テクニカルの候補（{tech['date']}）: 条件に当たった {tech['fired']} 銘柄のうち {len(tech['candidates'])} 件 → signals_tech/{tech['date']}.json")
    if reb is not None:                                       # 急落の候補（Claude が夕方に読む）
        rdir = Path(cfg["accounts"]["claude_rebound"].get("signals_dir", "signals_rebound"))
        rdir.mkdir(exist_ok=True)
        (rdir / f"{reb['date']}.json").write_text(json.dumps(reb, ensure_ascii=False, indent=1), encoding="utf-8")
        (Path("reports") / "decisions_rebound.md").write_text(reb_md, encoding="utf-8")
        n = sum(c["cause"] == "ext" for c in reb["candidates"])
        print(f"急落（{reb['date']}）: " + (reb["note"] or f"外の原因 {n} 件、そのほか {len(reb['candidates']) - n} 件") + f" → {rdir}/{reb['date']}.json")
    if sig is not None:                                       # Claude が夕方に読む材料
        Path("signals").mkdir(exist_ok=True)
        (Path("signals") / f"{sig['date']}.json").write_text(
            json.dumps(sig, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"きっかけ（{sig['date']}）: {len(sig['triggers'])} 件 → signals/{sig['date']}.json")
    ddir = cfg.get("accounts", {}).get("claude", {}).get("decisions_dir", "decisions")
    if Path(ddir).exists():
        cut = result["period"][1]                             # 終値が確定している最後の日まで
        o, c = opens[opens.index <= cut], closes[closes.index <= cut]
        sc = decisions.score(ddir, o, c, cfg["data"]["benchmark"], universe=universe, signals_dir="signals",
                             gap_limit=cfg.get("accounts", {}).get("claude", {}).get("gap_limit"))
        (Path("reports") / "decisions.md").write_text(decisions.score_markdown(sc, names), encoding="utf-8")
    tdir = cfg.get("accounts", {}).get("claude_tech", {}).get("decisions_dir")
    if tdir and Path(tdir).exists() and list(Path(tdir).glob("????-??-??.json")):
        cut = result["period"][1]
        o, c = opens[opens.index <= cut], closes[closes.index <= cut]
        sc = decisions.score(tdir, o, c, cfg["data"]["benchmark"], universe=universe,
                             gap_limit=cfg["accounts"]["claude_tech"].get("gap_limit"))
        text = decisions.score_markdown(sc, names).replace("# Claude の判断の採点", "# テクニカルの候補から Claude が選ぶ口座の、判断の採点", 1)
        (Path("reports") / "decisions_tech.md").write_text(text, encoding="utf-8")


def cmd_check_decisions(cfg, args):
    """Claude が書いた判断の形式を確かめる。誤りがあれば終了コード1。"""
    from . import decisions
    codes, _ = _universe(cfg)
    account = getattr(args, "account", "claude") or "claude"
    ddir = cfg.get("accounts", {}).get(account, {}).get("decisions_dir", "decisions" if account == "claude" else None)
    if not ddir:
        raise SystemExit(f"口座 {account} の判断の置き場が、config.toml にありません。")
    path = decisions.path_for(ddir, args.date)
    if not path.exists():
        raise SystemExit(f"{path} がありません。")
    doc, errs = decisions.load(ddir, args.date, codes)
    if account == "claude_tech" and doc is not None:
        cand = Path("signals_tech") / f"{args.date}.json"
        if not cand.exists():
            errs = errs + [f"{cand} がない（その日の候補を確かめられない）"]
        else:
            errs = errs + decisions.check_rank(doc, [c["code"] for c in json.loads(cand.read_text(encoding="utf-8"))["candidates"]])
    if account == "claude_rebound" and doc is not None:
        from . import rebound
        seen = Path(cfg["accounts"][account].get("signals_dir", "signals_rebound")) / f"{args.date}.json"
        if not seen.exists():
            errs = errs + [f"{seen} がない（その日の候補を確かめられない）"]
        else:
            sig = json.loads(seen.read_text(encoding="utf-8"))
            errs = errs + rebound.check(doc, sig["candidates"], [h["code"] for h in sig.get("account", {}).get("holdings", [])])
    if errs:
        print("形式の誤り:")
        for e in errs:
            print(" -", e)
        raise SystemExit(1)
    n = {a: sum(1 for it in doc["decisions"] if it["action"] == a) for a in decisions.ACTIONS}
    print(f"問題ありません（買う {n['buy']}、見送る {n['skip']}、続ける {n['hold']}、売る {n['sell']}）")


def cmd_check_outlook(cfg, args):
    """相場観の記録の形式を確かめる。誤りがあれば終了コード1。口座には触れない。"""
    from . import outlook
    path = Path("outlook") / f"{args.date}.json"
    if not path.exists():
        raise SystemExit(f"{path} がありません。")
    doc, errs = outlook.load(path)
    if errs:
        print("形式の誤り:")
        for e in errs:
            print(" -", e)
        raise SystemExit(1)
    print("問題ありません（" + "、".join(f"{outlook.LABEL[k]} {v:.0%}" for k, v in doc["p"].items()) + "）")


def cmd_dissent_targets(cfg, args):
    """反論役が書く銘柄を、決まりのとおりに出す。買うか見送るかは出さない（反論役に伝わらないように）。"""
    from . import dissent
    _, names = _universe(cfg)
    want = dissent.targets(".", args.date)
    print("\n".join(f"{c} {names.get(c, '')}" for c in want) if want else "対象の銘柄はありません。きょうは反論役の記録を書きません。")


def cmd_check_dissent(cfg, args):
    """反論役の記録の形式を確かめる。誤りがあれば終了コード1。口座には触れない。"""
    from . import dissent
    path = Path("dissent") / f"{args.date}.json"
    if not path.exists():
        raise SystemExit(f"{path} がありません。")
    doc, errs = dissent.load(".", args.date)
    if errs:
        print("形式の誤り:")
        for e in errs:
            print(" -", e)
        raise SystemExit(1)
    print("問題ありません（" + "、".join(f"{x['code']} {x['p_worse']:.0%}" for x in doc["items"]) + "）")


def cmd_demo(cfg, args):
    codes, names = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    opens, closes = data.make_synthetic(codes, bench)
    universe = [c for c in codes if c != bench]
    _finish(run_backtest(cfg, opens, closes, universe, names, "合成データ（動作確認用）", True), "demo")


INDEX_NAMES = {"1306": "TOPIX連動ETF", "1305": "TOPIX連動ETF", "1321": "日経225連動ETF",
               "^N225": "日経平均（指数そのもの。配当は入っていない。直接は売買できない）"}


def cmd_research(cfg, args):
    from . import research
    rc = cfg.get("research", {})
    cache = rc.get("cache_dir", "data_cache_research")
    codes, names = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    wanted = list(dict.fromkeys([bench] + rc.get("extra", []) + codes))
    if not args.no_fetch:
        print(f"{len(wanted)}銘柄の株価を {rc.get('start', cfg['data']['start'])} から取得します…")
        meta = research.fetch(wanted, rc.get("start", cfg["data"]["start"]), cache)
        print(f"保存しました: {meta['start']} 〜 {meta['end']}")
    frames, meta = research.load(cache)
    res = research.run(frames, meta, cfg, cutoff=settled_cutoff(), diagnose=args.diagnose)
    if args.diagnose:
        return
    path = research.write(res, {**names, **INDEX_NAMES})
    print(path.read_text(encoding="utf-8"))
    print(f"レポート: {path}")


def cmd_trigger_study(cfg, args):
    from . import research, trigger_study
    rc = cfg.get("research", {})
    cache = rc.get("cache_dir", "data_cache_research")
    codes, _ = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    codes = [c for c in codes if c != bench]
    if not args.no_fetch:
        start = rc.get("start", cfg["data"]["start"])
        print(f"{len(codes)}銘柄の株価と出来高を {start} から取得します…")
        research.fetch(codes, start, cache)
    frames, meta = research.load(cache)
    res = trigger_study.run(frames, meta, cfg, codes, rc.get("added", []), cutoff=settled_cutoff())
    path = trigger_study.write(res)
    print(path.read_text(encoding="utf-8"))
    print(f"レポート: {path}")


def cmd_lab_data(cfg, args):
    from . import lab
    meta = lab.fetch(cfg, refresh=args.refresh)
    how = "きょう取得済みのものを使います" if meta.get("reused") else "取得しました"
    print(f"分析用の株価：{how}（{meta['start']}〜{meta['end']}、取得日 {meta['fetched_on']}）。")
    if meta.get("missing"):
        print("取得できなかった銘柄：" + "、".join(meta["missing"]))


def cmd_lab_run(cfg, args):
    """research/ の下の分析スクリプトを動かす。株価がなければ先に取得する。"""
    import runpy
    import sys
    from . import lab
    path = lab.resolve_script(args.script)
    cache = Path(lab.settings(cfg)["cache_dir"])
    if not (cache / "close.csv").exists():
        cmd_lab_data(cfg, argparse.Namespace(refresh=False))
    rest = args.args[1:] if args.args[:1] == ["--"] else args.args
    sys.argv = [str(path), *rest]
    runpy.run_path(str(path), run_name="__main__")


def cmd_ai_map(cfg, args):
    from . import ai_map, research, trigger_study
    ac = cfg.get("ai_map", {})
    directory = ac.get("dir", "ai_map")
    table = ai_map.load_map(directory, ac.get("version", "v1"))
    events, problems = ai_map.load_events(Path(directory) / "events")
    print(f"地図：{len(table)} 銘柄。" + "、".join(
        f"{ch} {int((table[ch] != 0).sum())}" for ch in ai_map.CHANNELS) + f"。出来事の記録：{len(events)} 件。")
    for line in problems:
        print("形が正しくない記録：" + line)
    if not args.score:
        return
    cache = ac.get("cache_dir", "data_cache_aimap")
    if not args.no_fetch:
        print(f"{len(table)}銘柄の株価を取得します…")
        research.fetch(list(table.index), ac.get("start", "2026-01-01"), cache)
    frames, meta = research.load(cache)
    opens, _, _, _ = trigger_study.wide_frames(frames, settled_cutoff(), cfg["data"].get("max_daily_ratio", 1.6))
    res = ai_map.run(table, events, problems, opens, meta)
    path = ai_map.write(res)
    print(path.read_text(encoding="utf-8"))
    print(f"レポート: {path}")


def cmd_factors(cfg, args):
    from . import factors, research
    rc, fc = cfg.get("research", {}), cfg.get("factors", {})
    cache, dcache = rc.get("cache_dir", "data_cache_research"), fc.get("cache_dir", "data_cache_factors")
    codes, _ = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    added = set(rc.get("added", []))
    codes = [c for c in codes if c != bench and c not in added]
    start = rc.get("start", cfg["data"]["start"])
    if not args.no_fetch:
        print(f"{len(codes)}銘柄の株価と配当の記録を {start} から取得します…")
        research.fetch(codes, start, cache)
        factors.fetch_dividends(codes, start, dcache)
    frames, meta = research.load(cache)
    prices, dividends, splits = factors.load_dividends(dcache)
    if args.diagnose:
        print(factors.diagnose(frames, prices, dividends, cfg, codes, cutoff=settled_cutoff(), splits=splits))
        return
    res = factors.run(frames, prices, dividends, meta, cfg, codes, list(added), cutoff=settled_cutoff(), splits=splits)
    path = factors.write(res)
    print(path.read_text(encoding="utf-8"))
    print(f"レポート: {path}")


def cmd_tsmom(cfg, args):
    from . import research, tsmom
    tc = cfg.get("tsmom", {})
    cache, assets = tc.get("cache_dir", "data_cache_tsmom"), tc.get("assets", [])
    if not assets:
        raise SystemExit("config.toml の [tsmom] assets に、対象の資産がありません。")
    if not args.no_fetch:
        print(f"{len(assets)}資産の株価を {tc.get('start', '2007-01-01')} から取得します…")
        research.fetch([a["code"] for a in assets], tc.get("start", "2007-01-01"), cache)
    frames, meta = research.load(cache)
    res = tsmom.run(frames, meta, cfg, assets, cutoff=settled_cutoff())
    path = tsmom.write(res)
    print(path.read_text(encoding="utf-8"))
    print(f"レポート: {path}")


def cmd_screen(cfg, args):
    from . import fundamentals, jquants, research, screen
    sc = cfg.get("screen", {})
    cache = sc.get("cache_dir", "data_cache_screen")
    codes, _ = _universe(cfg)
    bench = cfg["data"]["benchmark"]
    codes = [c for c in codes if c != bench]
    if args.limit:                                            # 動作確認用：最初の数銘柄だけ
        codes = codes[:args.limit]
    wanted = [bench] + codes
    if not args.no_fetch:
        start = sc.get("start", cfg["data"]["start"])
        print(f"{len(wanted)}銘柄の株価を {start} から取得します…")
        research.fetch(wanted, start, cache)
        screen.fetch_prices(wanted, start, cache)
        print("決算の数字を J-Quants から取得します（無料プランは1分に5回までなので、初回は30分ほどかかります）…", flush=True)
        info = jquants.fetch_summaries(codes, cache, per_minute=sc.get("requests_per_minute", 5))
        print(f"取得 {info['fetched']} 銘柄、失敗 {len(info['failed'])} 銘柄")
    frames, meta = research.load(cache)
    prices, splits = screen.load_prices(cache)
    fund = fundamentals.to_frame(jquants.load_summaries(codes, cache))
    if args.diagnose:                                         # 件数だけを表示する。中身は出さない
        print("決算の数字の状態:", json.dumps(screen.diagnose(fund, codes), ensure_ascii=False))
        return
    res = screen.run(cfg, fund, frames, prices, splits, codes, cutoff=settled_cutoff(),
                     meta={"fetched_on": meta["fetched_on"]})
    path = screen.write(res)
    print(path.read_text(encoding="utf-8"))
    print(f"レポート: {path}")
    # 提案009：会社予想からの上振れの見込みと、その後の株価。もとからの銘柄だけ。まとめた数字だけを表示する
    from research.earnings import guidance_link
    added = set(cfg.get("research", {}).get("added", []))
    base = [c for c in codes if c not in added and c in frames["Open"].columns]
    cut = settled_cutoff()
    opens = frames["Open"].where(frames["Open"] > 0)
    link = guidance_link.run(fund, opens[opens.index <= cut] if cut is not None else opens, base,
                             (cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]) / 10_000)
    print("=====提案009ここから=====\n" + guidance_link.to_markdown(link) + "=====提案009ここまで=====")


def main(argv=None):
    p = argparse.ArgumentParser(prog="kabu", description="日本株の模擬売買ツール（実際の発注はしません）")
    p.add_argument("--config", default="config.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("backtest")
    pp = sub.add_parser("paper")
    pp.add_argument("--no-fetch", action="store_true", help="株価を取り直さずに進める")
    sub.add_parser("demo")
    pr = sub.add_parser("research")
    pr.add_argument("--no-fetch", action="store_true", help="株価を取り直さずに計算する")
    pr.add_argument("--diagnose", action="store_true", help="取得した株価の状態だけを表示して終わる")
    pc = sub.add_parser("check-decisions")
    pc.add_argument("date", help="判断の日（YYYY-MM-DD）")
    pc.add_argument("--account", default="claude", choices=["claude", "claude_tech", "claude_rebound"],
                    help="どの口座の判断か（claude_tech は、テクニカルの候補の口座。順位と、候補の全部が出ているかも確かめる）")
    po = sub.add_parser("check-outlook")
    po.add_argument("date", help="相場観の日（YYYY-MM-DD）")
    for name in ("dissent-targets", "check-dissent"):
        sub.add_parser(name).add_argument("date", help="判断の日（YYYY-MM-DD）")
    pt = sub.add_parser("trigger-study")
    pt.add_argument("--no-fetch", action="store_true", help="株価を取り直さずに計算する")
    pl = sub.add_parser("lab-data")
    pl.add_argument("--refresh", action="store_true", help="きょう取得済みでも取り直す")
    px = sub.add_parser("lab-run")
    px.add_argument("script", help="research/ の下の .py")
    px.add_argument("args", nargs=argparse.REMAINDER, help="スクリプトに渡す引数（-- のあとに書く。--asof のような指定もそのまま渡る）")
    pa = sub.add_parser("ai-map")
    pa.add_argument("--score", action="store_true", help="株価を取得して採点する")
    pa.add_argument("--no-fetch", action="store_true", help="株価を取り直さずに採点する")
    pf = sub.add_parser("factors")
    pf.add_argument("--no-fetch", action="store_true", help="株価と配当を取り直さずに計算する")
    pf.add_argument("--diagnose", action="store_true", help="データの状態だけを表示して終わる（成績は計算しない）")
    pm = sub.add_parser("tsmom")
    pm.add_argument("--no-fetch", action="store_true", help="株価を取り直さずに計算する")
    ps = sub.add_parser("screen")
    ps.add_argument("--no-fetch", action="store_true", help="株価と決算の数字を取り直さずに計算する")
    ps.add_argument("--diagnose", action="store_true", help="取得した決算の数字の件数だけを表示して終わる")
    ps.add_argument("--limit", type=int, default=0, help="最初のN銘柄だけで動かす（動作確認用）")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    {"fetch": cmd_fetch, "backtest": cmd_backtest, "paper": cmd_paper, "demo": cmd_demo,
     "research": cmd_research, "screen": cmd_screen, "check-decisions": cmd_check_decisions, "check-outlook": cmd_check_outlook,
     "dissent-targets": cmd_dissent_targets, "check-dissent": cmd_check_dissent,
     "trigger-study": cmd_trigger_study, "tsmom": cmd_tsmom, "factors": cmd_factors, "ai-map": cmd_ai_map,
     "lab-data": cmd_lab_data, "lab-run": cmd_lab_run}[args.cmd](cfg, args)
