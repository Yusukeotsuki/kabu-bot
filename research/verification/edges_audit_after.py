"""独立の点検の続き：**結果を見たあとに足した確認**（edges_audit.py の本番の数字が出てから書いた）

書いた人：Claude（監査役、2026-12-24）。2019年までだけ。新しい売買の案ではない。

    tools/lab.sh research/verification/edges_audit_after.py

1. 元のスクリプトとの食い違いの理由を、1つずつ確かめる（ここで初めて元のコードを読み込む）。
2. 19-1 の弱いところ（大きな暴落への集中、日経平均での弱さ、上げた月には出るか）を突く。
3. 50-2 から2005年を除く。
4. F-039 の「ふだん同じ日数持った場合との差」も、壊れた月を除いて測り直す。
"""
import importlib.util

import numpy as np
import pandas as pd

from kabu import lab


def module(name):
    spec = importlib.util.spec_from_file_location(name, f"research/verification/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ea = module("edges_audit")
pc, nm, tstat, line, table, LINE = ea.pc, ea.nm, ea.tstat, ea.line, ea.table, ea.LINE


def compare_a(d):
    """19-1：取引の集まりと、値動き・物差しの作り方を、片方ずつ入れ替える。"""
    cf = module("calendar_flows_b")
    f = lambda x: pd.DataFrame(x, index=d.days, columns=d.codes)
    g = cf.stock_grid(f(d.O), f(d.C))
    rule = ea.weekdays(ea.US_CLOSED, "1999-12-20", ea.END)
    real = rule.difference(pd.DatetimeIndex(ea.US_ADHOC))
    t = cf.trades(d.days, rule, real, g)
    s = cf.score(t[t.rule == "19-1"], g)
    w, a = ea.Windows(d), ea.anchors(d.days)
    ev = ea.thirteen(d, w, a)["19-1"]
    x = pd.Series(ea.excess(d, w, ev, by_month=False), index=d.days[ev[0]]).dropna()
    y = pd.Series(s.ex.to_numpy(), index=pd.DatetimeIndex(s.day))
    sig = pd.Series(np.r_[np.nan, ea.move(d, a["L"])], index=d.days[a["L"] - 3])
    pos = {k: i for i, k in enumerate(d.days)}
    chain = {k: g.ret(2 * (pos[k] + 3 - n) + 1, 2 * (pos[k] - 1) + 1) for k, n in zip(d.days[a["L"][1:] - 3], np.diff(a["L"]))}
    both = x.index.intersection(y.index)
    L = ["## 1. 元の計算との食い違い（19-1）", "",
         f"元のコードを同じ株価で動かすと {pc(tstat(y)['mean'])}、t値 {nm(tstat(y)['t'])}、{len(y)}回。",
         f"こちらだけにある回の買う日：{'、'.join(f'{k.date()}（下げ：こちら {pc(sig[k])}、元 {pc(float(chain[k]))}、差 {pc(x[k])}）' for k in x.index.difference(y.index)) or 'なし'}。",
         f"元だけにある回の買う日：{'、'.join(f'{k.date()}（下げ：こちら {pc(sig[k])}、元 {pc(float(chain[k]))}、差 {pc(y[k])}）' for k in y.index.difference(x.index)) or 'なし'}。",
         f"両方にある {len(both)}回だけで比べると、こちら {pc(x[both].mean())}（{nm(tstat(x[both])['t'])}）、元 {pc(y[both].mean())}（{nm(tstat(y[both])['t'])}）。1回ごとの食い違いの大きさは、平均 {pc((x[both] - y[both]).abs().mean())}。", "",
         "作り方の違い：こちらは「最初に同じ金額ずつ買い、そのまま持つ」。元は「毎日、同じ金額ずつに戻す」と計算している。提案の文章は、どちらとも読める。", ""]
    return L


def compare_b(p, d):
    """50-2：取引の集まりの食い違いと、壊れた月の数え方。"""
    td, au = module("time_of_day"), module("time_of_day_audit")
    c = p.codes("original")
    O, C, V = p.opens[c], p.closes[c], p.volumes[c].fillna(0)
    t = au.rule_50_2(O, C, V)
    n, m, tv = td.monthly(t)
    q = ea.play(d)
    mine = set(zip(d.days[q["t"].to_numpy(int)], [d.codes[j] for j in q["j"]]))
    his = set(zip(pd.DatetimeIndex(t.day), t.code))
    vol = (V > 0).sum(axis=1)
    empty, off = set(vol.index[vol < ea.MIN_NAMES]), set(C.index.difference(d.days))
    before = dict(zip(C.index[1:], C.index[:-1]))
    only = his - mine
    why = {"前の行が、売買の記録のない日（前日の終値が古いか、埋め草）": sum(before.get(k) in empty for k, _ in only),
           "休みの日の行、またはその次の日": sum(k in off or before.get(k) in off for k, _ in only)}
    bad = au.broken_months(O, C)
    his_bad = {k.year * 100 + k.month for k in bad.index}
    fill = {}
    for k in sorted(his_bad - d.broken):
        days = [x for x in empty if x.year * 100 + x.month == k]
        fill[k] = "、".join(str(x.date()) for x in days) or "なし"
    fine = lambda x: x[~pd.DatetimeIndex(x.day).to_period("M").isin(bad.index)]
    keep = t[np.array([(k, s) in mine for k, s in zip(pd.DatetimeIndex(t.day), t.code)], bool)]
    L = ["## 2. 元の計算との食い違い（50-2）", "",
         f"元のコードを同じ株価で動かすと {pc(m)}、t値 {nm(tv)}、{n}か月、{len(t)}回。こちらは {len(q)}回。両方にある取引は {len(his & mine)}回、元だけ {len(only)}回、こちらだけ {len(mine - his)}回。",
         f"元だけにある取引の理由：{'、'.join(f'{k} {v}回' for k, v in why.items())}。元の計算から、こちらにもある取引だけを残すと {pc(td.monthly(keep)[1])}、t値 {nm(td.monthly(keep)[2])}、{td.monthly(keep)[0]}か月。",
         f"壊れた月：元は {len(his_bad)}、こちらは {len(d.broken)}。元だけ：{'、'.join(f'{k}（その月の、売買の記録がない日：{v}）' for k, v in fill.items()) or 'なし'}。こちらだけ：{'、'.join(map(str, sorted(d.broken - his_bad))) or 'なし'}。",
         f"元の壊れた月を除いた数字は {pc(td.monthly(fine(t))[1])}、t値 {nm(td.monthly(fine(t))[2])}。", ""]
    return L


def more_a(d):
    w, a = ea.Windows(d), ea.anchors(d.days)
    tr = ea.thirteen(d, w, a)
    lag = dict(zip(a["L"][1:], a["L"][:-1]))
    L = ["## 3. 19-1 の弱いところ", ""]
    i = tr["19-1"][0]
    x = ea.excess(d, w, tr["19-1"], by_month=False)
    prev = np.array([lag[j + 3] for j in i])
    K, sig, r = (i - 1) - prev, ea.basket(d, prev, i - 1, "C"), tr["19-1"][4]
    yr = np.asarray(d.days.year[i])
    near, num = ea.matched(d, w, i, K, sig, a["L"], True)
    wide, _ = ea.matched(d, w, i, K, sig, a["L"], False)
    ok = np.isfinite(x)
    lost = [f"{d.days[j].year}-{d.days[j].month:02d}（{pc(s, 1)}）" for j, s, k, o in zip(i, sig, num, ok) if k < 5 and o]
    L += [f"下げ幅の近い日が5日に満たず、いちばん厳しい比べ方から外れた回：{'、'.join(lost) or 'なし'}。", ""]
    big = sig <= -0.10
    rows = []
    for name, k in (("全部", ok), ("10%以上下げた月だけ", big), ("**10%以上下げた月を除く**", ~big), ("2000〜2005年", yr <= 2005), ("2006〜2011年", (yr >= 2006) & (yr <= 2011)), ("2012年〜", yr >= 2012),
                    ("壊れた月を除く", ~d.bad_day[i]), ("2008年10月を除く", ~((yr == 2008) & (d.days.month[i] == 10))), ("10%以上下げた月と、壊れた月を除く", ~big & ~d.bad_day[i])):
        s1, s2, s3 = tstat(x[k & ok]), tstat((r - wide)[k & ok]), tstat((r - near)[k & ok])
        rows.append([name, s1["n"], f"{pc(s1['mean'])}（{nm(s1['t'])}）", f"{pc(s2['mean'])}（{nm(s2['t'])}）", f"{pc(s3['mean'])}（{nm(s3['t'])}、{s3['n']}回）"])
    L += table(["19-1 の回", "回数", "ふつうの物差しとの差（費用込み、t値）", "月末以外で3%以上下げたあととの差（費用の前、t値）", "下げ幅も近いものとの差（費用の前、t値、回数）"], rows)

    L += ["### 上げた月でも、逆の動き（下げ）が出るか", "", "年金などが比率を戻すために売買しているのなら、上げた月の月末には下げが出るはず。", ""]
    j = tr["19-2"][0]
    pj = np.array([lag[k + 3] for k in j])
    Ku, su, ru = (j - 1) - pj, ea.basket(d, pj, j - 1, "C"), tr["19-2"][4]
    yu = w.yard("O", 3, j)
    t = np.arange(len(d.days))
    far = np.min(np.abs(t[:, None] - (a["L"] - 4)[None, :]), axis=1) > 3
    fwd, other = np.r_[w.get("O", 3)[1:], np.nan], []
    for b, k, m in zip(j, Ku, su):
        f = np.nan_to_num(ea.basket(d, t - k, t, "C"), nan=-9)
        q = far & (np.abs(t - b + 1) <= ea.SPAN) & (f >= 0.03) & (np.abs(f - m) <= max(0.01, m / 4)) & np.isfinite(fwd)
        other.append(fwd[q].mean() if q.sum() >= 5 else np.nan)
    L += table(LINE, [line("上げた月の月末の値動き − ふつうの物差し（費用の前。マイナスなら下げ）", tstat(ru - yu)), line("同じくらい上げた、月末以外の日のあととの差（費用の前）", tstat(ru - np.array(other)))])

    L += ["### 4日間のうち、どこで上がったか（全部の回、費用の前、ふつうの日の同じ時間帯との差）", ""]
    rows = []
    for name, kind, h, o in (("後ろから4番目の日の日中（始値→終値）", "O", 0, 0), ("4番目の終値→3番目の終値", "C", 1, 0), ("3番目→2番目", "C", 1, 1), ("2番目→最後の日", "C", 1, 2), ("（売ったあと）最後の日→翌月の初日", "C", 1, 3), ("（売ったあと）翌月の初日→5日目", "C", 4, 4)):
        b = i + o
        rows.append(line(name, tstat(w.get(kind, h)[b] - w.yard(kind, h, b))))
    L += table(LINE, rows)

    L += ["### 指数で買った場合（日経平均。始値は使わない。配当は入っていない）", ""]
    rows = []
    for name, b, h in (("後ろから5番目の終値で買う（合図と同じ値段なので、実際には買えない）", i - 1, 4), ("後ろから4番目の終値で買う（1日遅れ。実際に買える）", i, 3)):
        w2 = ea.Windows(d)
        w2.cache["N", h] = np.r_[d.n225[h:] / d.n225[:-h] - 1, np.full(h, np.nan)]
        e = w2.cache["N", h][b] - w2.yard("N", h, b)
        rows += [line(name + "、費用0.40%", tstat(e - 0.004)), line(name + "、費用0.10%（先物の目安）", tstat(e - 0.001)), line(name + "、費用0.10%、10%以上下げた月を除く", tstat((e - 0.001)[~big]))]
    L += table(LINE, rows)
    return L


def more_b(d):
    q = ea.play(d, days=~d.bad_day)
    m = ea.months_of(d, q)
    y = np.asarray(m.index) // 100
    rows = [line("壊れた月を除く", tstat(m)), line("さらに2005年を除く", tstat(m[y != 2005]))]
    q2 = q[q["ex"].rank(ascending=False) > 10]
    rows += [line("壊れた月と、いちばん良い10回の取引を除く", tstat(ea.months_of(d, q2)))]
    return ["## 4. 50-2 から良い年と良い取引を除く", ""] + table(LINE, rows)


def more_c(p, d):
    u = module("rebound_unseen")
    c = p.codes("original")
    C, O = p.closes[c], p.opens[c]
    M = p.index_closes["^N225"].reindex(C.index)
    t = u.play(C, O, M, "2001-01-01", "2019-12-31")
    pos = {k: i for i, k in enumerate(C.index)}
    buy = pd.DatetimeIndex([C.index[pos[k] + 1] for k in t["day"]])
    t["bad"] = np.isin(buy.year * 100 + buy.month, list(d.broken))
    rows = []
    for cause, name in (("ext", "外の原因"), ("own", "自社の原因")):
        for label, k in (("全部", t["bad"] | ~t["bad"]), ("**壊れた月に買ったものを除く**", ~t["bad"]), ("2012年〜2019年", pd.Series(buy.year >= 2012, index=t.index))):
            e = t[(t["cause"] == cause) & k]
            f = lambda x: "%s（%s）" % (lab.pct(u.q(e, x)["mean"]), lab.num(u.q(e, x)["t"]))
            rows.append([f"{name}、{label}", len(e), u.q(e, e["ret"])["n"], lab.pct(u.q(e, e["ret"])["mean"]), f(e["ret"] - e["usual"]), f(e["ex"]), f(e["adj"])])
    codes = pd.Series([1] * len(t), index=t["name"]).groupby(level=0).size()
    return ["## 5. F-039：ふだん同じ日数持った場合との差", "", "F-039 の追記（戻るかどうかは、ふだんと比べる）と同じ見方。「ふだん」は2001〜2019年に同じ日数だけ全銘柄を持った平均。", ""] + table(
        ["", "回数", "四半期", "損益そのもの", "ふだんとの差（t値）", "同じ日に買った全銘柄との差（t値）", "反応の強さも引いた差（t値）"], rows) + [
        f"対象はもとからの {len(c)} 銘柄（12月23日の F-039 のレポートは120銘柄。その日に取得できた銘柄の数が違う）。急落があったのは {len(codes)} 銘柄。", ""]


def main():
    p, d = ea.load()
    L = ["# 19-1・50-2・F-039 の点検の続き（結果を見たあとに足した確認、2019年まで）", "",
         f"Claude（監査役）、{lab._today()}。株価は Yahoo Finance（{p.meta.get('fetched_on')} 取得）、{d.days[0].date()}〜{d.days[-1].date()}。2020年以降は読み込んでいない。**過去の動きであり、将来を保証しない。売買はしていない。**",
         "本番の点検は `edges-audit-run` のレポート。ここにあるものは、その数字を見たあとに足したので、証拠としては弱い。", ""]
    L += compare_a(d) + compare_b(p, d) + more_a(d) + more_b(d) + more_c(p, d)
    path = f"research/verification/{lab._today()}-edges-audit-after.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
