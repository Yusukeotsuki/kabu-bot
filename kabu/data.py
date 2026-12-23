"""株価データの取得・保存・読み込み。

株価は分割などを調整済みの始値と終値を使う。表は 行=日付、列=銘柄コード。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_universe(path: str | Path) -> pd.DataFrame:
    """対象銘柄。列は code, name と、あれば theme（関心のあるテーマ。空ならテーマなし）。"""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "theme" not in df.columns:
        df["theme"] = ""
    return df.drop_duplicates("code").reset_index(drop=True)


# ---- 実データ（yfinance） ----
def fetch_yfinance(codes: list[str], start: str, chunk: int = 40, with_volume: bool = False):
    """Yahoo Financeから日足を取得する。戻り値は (始値表, 終値表, 取れなかった銘柄)。

    with_volume=True なら、4つ目に出来高の表を足して返す（きっかけの検出に使う）。
    """
    import yfinance as yf

    opens, closes, volumes = [], [], []
    for i in range(0, len(codes), chunk):
        part = codes[i:i + chunk]
        tickers = [f"{c}.T" for c in part]
        df = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                         group_by="column", threads=True)
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, tickers[:1]])
        o, c = df["Open"].copy(), df["Close"].copy()
        o.columns = [str(t).replace(".T", "") for t in o.columns]
        c.columns = [str(t).replace(".T", "") for t in c.columns]
        opens.append(o)
        closes.append(c)
        if with_volume and "Volume" in df.columns.get_level_values(0):
            v = df["Volume"].copy()
            v.columns = [str(t).replace(".T", "") for t in v.columns]
            volumes.append(v)
    if not closes:
        raise RuntimeError("株価を1件も取得できませんでした。通信状況を確認してください。")
    opens_df = _clean(pd.concat(opens, axis=1))
    closes_df = _clean(pd.concat(closes, axis=1))
    got = [c for c in codes if c in closes_df.columns and closes_df[c].notna().sum() > 0]
    missing = [c for c in codes if c not in got]
    if with_volume:
        vol = _clean(pd.concat(volumes, axis=1)) if volumes else pd.DataFrame(index=closes_df.index)
        return opens_df[got], closes_df[got], missing, vol.reindex(columns=got)
    return opens_df[got], closes_df[got], missing


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.duplicated()]
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(how="all")


# ---- 異常値の確認 ----
def quality_filter(opens: pd.DataFrame, closes: pd.DataFrame, max_ratio: float = 1.6,
                   revert_days: int = 5):
    """取引所の値幅制限では起こりえない動きを、データの異常として扱う。

    東証には1日の値幅制限があるので、大型株の終値が前日の1.6倍超や1/1.6未満になることは
    通常ない。そういう動きは配信データ側の誤り（分割の調整漏れなど）とみなす。
      - 数日以内に元の水準へ戻るもの → その日だけ欠損にする（値は作らない）
      - 直近に起きてまだ戻っていないもの → 確認できるまで欠損にする
      - 戻らないもの → その銘柄を対象から外す
    戻り値は (始値表, 終値表, 見つかった問題)。
    """
    opens, closes = opens.copy(), closes.copy()
    thr = float(np.log(max_ratio))
    masked, excluded = [], []
    for code in closes.columns:
        valid = closes[code].dropna()
        if len(valid) < 2:
            continue
        logp = np.log(valid.to_numpy(dtype=float))
        idx = valid.index
        bad_days: list = []
        p, n, drop = 1, len(logp), False
        while p < n:
            if abs(logp[p] - logp[p - 1]) <= thr:
                p += 1
                continue
            back = next((q for q in range(p + 1, min(p + revert_days, n - 1) + 1)
                         if abs(logp[q] - logp[p - 1]) <= thr / 2), None)
            if back is not None:
                bad_days.extend(idx[p:back])
                p = back + 1
            elif p >= n - revert_days:
                bad_days.extend(idx[p:])          # 直近でまだ判定できない
                break
            else:
                drop = True
                break
        if drop:
            excluded.append(code)
            continue
        if bad_days:
            closes.loc[bad_days, code] = np.nan
            opens.loc[[d for d in bad_days if d in opens.index], code] = np.nan
            masked.append({"code": code, "days": [d.strftime("%Y-%m-%d") for d in bad_days]})
    # 同じ日の始値と終値がかけ離れている日も欠損にする
    common = [c for c in closes.columns if c in opens.columns]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(np.log(opens[common] / closes[common]))
    odd = gap > thr
    for code in [c for c in common if bool(odd[c].any())]:
        days = list(odd.index[odd[code]])
        opens.loc[days, code] = np.nan
        closes.loc[days, code] = np.nan
        masked.append({"code": code, "days": [d.strftime("%Y-%m-%d") for d in days]})
    return opens, closes, {"masked": masked, "excluded": excluded, "max_ratio": max_ratio}


# ---- キャッシュ ----
def save_cache(cache_dir: str | Path, opens: pd.DataFrame, closes: pd.DataFrame, meta: dict):
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    opens.to_csv(d / "open.csv")
    closes.to_csv(d / "close.csv")
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def save_volume(cache_dir: str | Path, volumes: pd.DataFrame) -> None:
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    volumes.to_csv(d / "volume.csv")


def load_volume(cache_dir: str | Path) -> pd.DataFrame | None:
    path = Path(cache_dir) / "volume.csv"
    if not path.exists():
        return None
    v = pd.read_csv(path, index_col=0, parse_dates=True)
    v.columns = v.columns.astype(str)
    return v


def fetch_index(symbol: str, start: str, cache_dir: str | Path) -> bool:
    """指数（日経平均 ^N225 など）の終値を1つ取って index.csv に保存する。取れなければ、前に取ったものも消して False を返す。

    取れなくても止めない。指数を使うのは一部の口座だけで、ほかの口座の毎日の実行まで止めないため。代わりの値は作らない。
    """
    path = Path(cache_dir) / "index.csv"
    path.unlink(missing_ok=True)
    try:
        import yfinance as yf
        df = yf.download([symbol], start=start, auto_adjust=True, progress=False, group_by="column")
        close = _clean(df["Close"] if isinstance(df["Close"], pd.DataFrame) else df[["Close"]])
        close.columns = [symbol]
        if close[symbol].notna().sum() == 0:
            return False
    except Exception as e:                                     # 通信やサイトの都合で起きる失敗は、種類を選ばず「取れなかった」にする
        print(f"{symbol} を取得できませんでした（{type(e).__name__}）")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(path)
    return True


def load_index(cache_dir: str | Path) -> pd.Series | None:
    path = Path(cache_dir) / "index.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0] if path.exists() else None


def load_cache(cache_dir: str | Path):
    d = Path(cache_dir)
    if not (d / "close.csv").exists():
        raise FileNotFoundError("株価データがまだありません。先に `python -m kabu fetch` を実行してください。")
    opens = pd.read_csv(d / "open.csv", index_col=0, parse_dates=True)
    closes = pd.read_csv(d / "close.csv", index_col=0, parse_dates=True)
    opens.columns = opens.columns.astype(str)
    closes.columns = closes.columns.astype(str)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return opens, closes, meta


# ---- 合成データ（動作確認専用。成績の判断には使えない） ----
def make_synthetic(codes: list[str], benchmark: str, n_days: int = 1500, seed: int = 7,
                   end: str = "2026-12-11"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=n_days)
    market = rng.normal(0.0003, 0.009, n_days)
    opens, closes = {}, {}
    for code in [benchmark] + [c for c in codes if c != benchmark]:
        if code == benchmark:
            rets, p0 = market, 2000.0
        else:
            beta = rng.uniform(0.6, 1.4)
            drift = rng.normal(0.0, 0.0002)
            rets = beta * market + rng.normal(drift, rng.uniform(0.008, 0.02), n_days)
            p0 = float(rng.uniform(400, 4500))
        close = p0 * np.cumprod(1 + rets)
        prev = np.concatenate([[p0], close[:-1]])
        open_ = prev * (1 + rng.normal(0, 0.004, n_days))
        opens[code], closes[code] = open_, close
    o = pd.DataFrame(opens, index=dates)
    c = pd.DataFrame(closes, index=dates)
    o.index.name = c.index.name = "date"
    return o, c
