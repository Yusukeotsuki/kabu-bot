"""決算研究用の入力チェック。日次の判断や口座からは独立。"""
import hashlib
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

JST = ZoneInfo("Asia/Tokyo")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSONのキーが重複しています")
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def check_time(day, now):
    start = datetime.combine(pd.Timestamp(day).date(), time(16), JST)
    require(start <= now < start + timedelta(hours=17), "記録は当日16時から翌朝9時前まで")


def clean_prices(opens, closes):
    """前回の正常な終値だけを参照。始値の判定には同日の終値も使わない。"""
    masked = []
    last = np.full(len(closes.columns), np.nan)
    c = closes.to_numpy(dtype=float, copy=True)
    o = None if opens is None else opens.reindex_like(closes).to_numpy(dtype=float, copy=True)
    for i, day in enumerate(closes.index):
        for values, label in ((o, "open"), (c, "close")):
            if values is None:
                continue
            px = values[i]
            bad = (px > last * 1.6) | (px < last / 1.6) | (px <= 0) | np.isinf(px)
            for code in closes.columns[bad]:
                masked.append({"code": code, "name": label, "days": [str(day.date())]})
            px[bad] = np.nan
        last = np.where(np.isfinite(c[i]), c[i], last)
    return (
        None if o is None else pd.DataFrame(o, index=closes.index, columns=closes.columns),
        pd.DataFrame(c, index=closes.index, columns=closes.columns),
        masked,
    )


def probability(p):
    return type(p) in (float, int) and 0 <= p <= 1


def local_path(path):
    """Keep CLI outputs in the ignored working directory, including resolved symlinks."""
    root = Path.cwd() / "work"
    dest = Path(path).resolve()
    require(not root.is_symlink() and root in dest.parents, "出力先は work/ 配下にしてください")
    return dest
