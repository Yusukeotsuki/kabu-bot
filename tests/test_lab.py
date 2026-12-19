"""分析の実験室（kabu/lab.py）の確認。株価は作り物。"""

import numpy as np
import pandas as pd
import pytest

from kabu import lab

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODES = [f"S{i:02d}" for i in range(20)]


def panel(n=400, end="2026-12-11", seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    closes = pd.DataFrame(1000 * np.cumprod(1 + rng.normal(0.0003, 0.01, (n, len(CODES))), axis=0), index=idx, columns=CODES)
    opens = closes.shift(1).fillna(1000.0)
    ix = pd.DataFrame({"1306": 400.0}, index=idx)
    return lab.Panel(opens=opens, closes=closes, highs=closes * 1.01, volumes=pd.DataFrame(1e6, index=idx, columns=CODES),
                     index_opens=ix, index_closes=ix, names={c: c for c in CODES}, themes={}, original=CODES[:15],
                     added=CODES[15:], cost=0.002, meta={"fetched_on": "作り物"}, issues={"trimmed": {}})


def test_forward_buys_next_open_and_charges_cost_on_both_sides():
    p = panel()
    f = lab.forward(p.opens, hold=20, cost=0.002)
    t = 100
    want = p.opens.iloc[t + 21] * 0.998 / (p.opens.iloc[t + 1] * 1.002) - 1
    pd.testing.assert_series_equal(f.iloc[t], want, check_names=False)
    g = lab.forward(p.opens, hold=5, closes=p.closes)                       # 買った日を1日目と数えて、5日目の終値で売る
    pd.testing.assert_series_equal(g.iloc[t], p.closes.iloc[t + 5] / p.opens.iloc[t + 1] - 1, check_names=False)
    assert f.iloc[-21:].isna().all().all()                                  # 売る日がまだ来ていない行は欠損


def test_forward_does_not_depend_on_prices_up_to_the_signal_day():
    p = panel()
    changed = p.opens.copy()
    changed.iloc[:101] *= 3.0                                               # 印を付ける日（100）までの始値を変える
    pd.testing.assert_series_equal(lab.forward(p.opens, 20).iloc[100], lab.forward(changed, 20).iloc[100])


def test_spaced_keeps_events_at_least_gap_apart_and_decides_in_order():
    flags = pd.Series([True, True, False, True, True, False, False, True], index=pd.bdate_range("2026-01-05", periods=8))
    assert list(lab.spaced(flags, 3)) == [True, False, False, True, False, False, False, True]
    later = flags.copy()
    later.iloc[5:] = True                                                   # あとの日を変えても、前の日の採否は変わらない
    assert list(lab.spaced(later, 3))[:5] == [True, False, False, True, False]


def test_event_study_compares_with_the_same_day_and_counts_days_not_stocks():
    p = panel()
    fwd = pd.DataFrame(0.01, index=p.closes.index, columns=CODES)
    fwd["S00"] = 0.05
    mask = pd.DataFrame(False, index=fwd.index, columns=CODES)
    mask.loc[fwd.index[10:13], ["S00", "S01"]] = True
    res = lab.event_study(fwd, mask)
    assert res["n_events"] == 6 and res["diff"]["n"] == 3                   # 6件あっても、日は3つ
    every = (0.05 + 0.01 * 19) / 20
    assert abs(res["picked"]["mean"] - 0.03) < 1e-12 and abs(res["diff"]["mean"] - (0.03 - every)) < 1e-12


def test_stats_and_periods():
    s = lab.stats([0.01, -0.02, 0.03, 0.02])
    assert s["n"] == 4 and abs(s["mean"] - 0.01) < 1e-12 and s["win"] == 0.75 and s["worst"] == -0.02
    assert lab.stats([])["n"] == 0 and lab.stats([0.01, 0.01])["t"] is None
    ser = pd.Series([0.01, 0.02, 0.03], index=pd.to_datetime(["2019-06-03", "2020-06-01", "2021-06-01"]))
    out = lab.by_period(ser, [("前", None, "2019-12-31"), ("後", "2020-01-01", None)])
    assert out["前"]["n"] == 1 and out["後"]["n"] == 2


def test_panel_separates_added_stocks_and_records_which_years_were_looked_at():
    p = panel(n=2200)
    assert p.codes("original") == CODES[:15] and p.codes("added") == CODES[15:] and len(p.codes("all")) == 20
    dev = p.dev()
    assert dev.closes.index[-1] < pd.Timestamp(lab.HOLDOUT_FROM) and p.touched == {"dev"}
    hold = p.holdout()
    assert hold.closes.index[0] >= pd.Timestamp(lab.HOLDOUT_FROM) and p.touched == {"dev", "holdout"}


def test_report_requires_a_question_and_rules_and_states_the_conditions(tmp_path):
    p = panel(n=2200)
    with pytest.raises(ValueError):
        lab.Report("x", "題名", p, question="", rules=["a"])
    with pytest.raises(ValueError):
        lab.Report("x", "題名", p, question="問い", rules=[])
    p.dev()
    rep = lab.Report("x", "題名", p, question="問い", rules=["決まり1"])
    rep.h("結果")
    rep.table(rep.STATS_HEADERS, [rep.stats_row("差", lab.stats([0.01, 0.02, -0.01]))])
    rep.limit("固有の限界")
    md = rep.save(tmp_path).read_text(encoding="utf-8")
    assert "## 問い" in md and "決まり1" in md and "片道 0.20%" in md and "固有の限界" in md and "生き残りの偏り" in md
    assert "2020年より前" in md and "取り分けた年を見ている" not in md
    p.holdout()
    assert "取り分けた年を見ている" in rep.markdown()


def test_only_scripts_under_research_can_be_run(tmp_path):
    (tmp_path / "research" / "lab").mkdir(parents=True)
    (tmp_path / "research" / "lab" / "ok.py").write_text("print(1)\n")
    (tmp_path / "research" / "note.md").write_text("x")
    (tmp_path / "evil.py").write_text("print(1)\n")
    assert lab.resolve_script("research/lab/ok.py", tmp_path).name == "ok.py"
    for bad in ("evil.py", "research/../evil.py", "research/note.md", "research/lab/missing.py", "/etc/passwd"):
        with pytest.raises(ValueError):
            lab.resolve_script(bad, tmp_path)


def test_lab_run_passes_option_like_arguments_through_to_the_script(tmp_path, monkeypatch, capsys):
    from kabu import cli
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "echo.py").write_text("import sys\nprint('|'.join(sys.argv[1:]))\n")
    (tmp_path / "data_cache_lab").mkdir()
    (tmp_path / "data_cache_lab" / "close.csv").write_text("date\n")          # 株価の取得は起きない
    (tmp_path / "config.toml").write_text((ROOT / "config.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cli.main(["lab-run", "research/echo.py", "--", "study", "6501", "--asof", "2026-12-18", "--ma", "200"])
    assert capsys.readouterr().out.strip() == "study|6501|--asof|2026-12-18|--ma|200"
    cli.main(["lab-run", "research/echo.py"])
    assert capsys.readouterr().out.strip() == ""


def test_only_report_files_under_research_are_passed_between_jobs(tmp_path):
    import importlib.util
    import subprocess
    spec = importlib.util.spec_from_file_location("lab_files", ROOT / "tools" / "lab_files.py")
    lf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lf)
    repo, out, dst = tmp_path / "repo", tmp_path / "out", tmp_path / "dst"
    for d in (repo / "research" / "lab", repo / "state", out, dst / "research"):
        d.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "research" / "lab" / "old.md").write_text("前からある")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"], cwd=repo, check=True)
    (repo / "research" / "lab" / "new.md").write_text("レポート")
    (repo / "research" / "lab" / "new.json").write_text("{}")
    (repo / "research" / "lab" / "new.py").write_text("print(1)")           # スクリプトは通さない
    (repo / "research" / "lab" / "big.md").write_text("x" * (lf.MAX_BYTES + 1))
    (repo / "state" / "claude.json").write_text("{}")                        # research/ の外は通さない
    (repo / "research" / "lab" / "link.md").symlink_to(repo / "state" / "claude.json")
    assert lf.collect(out, repo) == ["research/lab/new.json", "research/lab/new.md"]
    # 受け取る側：途中で紛れ込んだファイルがあっても、research/ の下の .md と .json しか受け取らない
    (out / "state").mkdir()
    (out / "state" / "claude.json").write_text("{}")
    (out / "research" / "evil.py").write_text("print(1)")
    (out / "config.toml").write_text("x")
    assert lf.accept(out, dst) == ["research/lab/new.json", "research/lab/new.md"]
    assert sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file()) == ["research/lab/new.json", "research/lab/new.md"]
    assert not lf.allowed("research/../state/x.md", out) and not lf.allowed("/etc/passwd.md", out)


def test_prices_fetched_before_the_close_are_not_reused_after_it(tmp_path, monkeypatch):
    import json
    calls = []

    def fake_fetch(codes, start, cache):
        calls.append(len(codes))
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        meta = {"provider": "作り物", "fetched_on": lab._today(), "start": start, "end": "2026-12-18", "missing": []}
        (cache / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    monkeypatch.setattr(lab.research, "fetch", fake_fetch)
    (tmp_path / "universe.csv").write_text("code,name,theme\n6501,日立製作所,\n", encoding="utf-8")
    cfg = {"data": {"universe_file": "universe.csv", "benchmark": "1306"}, "lab": {"dividends": False}}
    morning = pd.Timestamp("2026-12-21 10:00", tz="Asia/Tokyo")
    evening = pd.Timestamp("2026-12-21 18:00", tz="Asia/Tokyo")
    assert lab.session(morning) == "open" and lab.session(evening) == "close"
    monkeypatch.setattr(lab, "session", lambda now=None: "open")
    assert lab.fetch(cfg, tmp_path)["reused"] is False
    assert lab.fetch(cfg, tmp_path)["reused"] is True                      # 同じ日の、同じ時間帯なら使い回す
    monkeypatch.setattr(lab, "session", lambda now=None: "close")
    assert lab.fetch(cfg, tmp_path)["reused"] is False                     # 終値が確定したあとは、取り直す
    assert lab.fetch(cfg, tmp_path)["reused"] is True
    assert len(calls) == 2


def test_charts_handoff_accepts_only_real_png(tmp_path):
    """チャートの受け渡し：日付/コード.png の形の、本物の PNG だけを通す。"""
    from tools import lab_files
    src, dst = tmp_path / "in", tmp_path / "out"
    (src / "2026-12-18").mkdir(parents=True)
    png = lab_files.PNG_MAGIC + b"x" * 100
    (src / "2026-12-18" / "6501.png").write_bytes(png)
    (src / "2026-12-18" / "evil.png").write_bytes(png)                 # 名前がコードでない
    (src / "2026-12-18" / "7203.png").write_bytes(b"#!/bin/sh\necho")   # 中身が PNG でない
    (src / "2026-12-18" / "8035.png").write_bytes(lab_files.PNG_MAGIC + b"x" * (lab_files.MAX_CHART_BYTES + 1))
    (src / "run.sh").write_text("echo")
    (src / "2026-12-18" / "6723.png").symlink_to(src / "2026-12-18" / "6501.png")
    assert lab_files.charts(src, dst) == ["2026-12-18/6501.png"]
    assert [p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()] == ["2026-12-18/6501.png"]
