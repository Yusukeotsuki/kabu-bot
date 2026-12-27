"""反論役（dissent/）の答え合わせ。決まりは dissent/README.md。

    tools/lab.sh research/dissent/score.py            画面に出すだけ
    tools/lab.sh research/dissent/score.py -- --save  research/dissent/score.md に残す
"""
import sys
from pathlib import Path

import pandas as pd

from kabu import dissent, lab
from kabu.runner import load_config, settled_cutoff


def main():
    if not list(Path("dissent").glob("????-??-??.json")):
        print("反論役の記録は、まだありません。採点するものがないので、何もしません。")
        return
    cfg = load_config()
    P = lab.load(cfg, cutoff=settled_cutoff())
    codes = pd.read_csv("universe.csv", dtype=str).code.tolist()
    text = dissent.markdown(*dissent.collect(".", P.opens, P.closes, codes), str(P.closes.index[-1].date()))
    print(text)
    if "--save" in sys.argv:
        Path("research/dissent/score.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
