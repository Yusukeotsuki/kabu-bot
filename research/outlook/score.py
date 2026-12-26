"""相場観（outlook/）の答え合わせ。決まりは outlook/README.md。

    tools/lab.sh research/outlook/score.py            画面に出すだけ
    tools/lab.sh research/outlook/score.py -- --save  research/outlook/score.md に残す
"""
import sys
from pathlib import Path

from kabu import lab, outlook
from kabu.runner import load_config, settled_cutoff


def main():
    if not list(Path("outlook").glob("????-??-??.json")):
        print("相場観の記録は、まだありません。採点するものがないので、何もしません。")
        return
    close = lab.load(load_config(), cutoff=settled_cutoff()).index_closes[outlook.INDEX]
    text = outlook.markdown(*outlook.collect("outlook", close), str(close.dropna().index[-1].date()))
    print(text)
    if "--save" in sys.argv:
        Path("research/outlook/score.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
