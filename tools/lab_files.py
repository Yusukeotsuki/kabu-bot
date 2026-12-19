"""分析の実験室で、スクリプトが作ったレポートを受け渡す。

    python tools/lab_files.py collect 出力先      いまの作業場所で、research/ の下に新しくできた .md と .json を出力先に写す
    python tools/lab_files.py accept 受け取り元   受け取り元にあるファイルのうち、research/ の下の .md と .json だけを作業場所に写す

スクリプトを動かす仕事（書き込みの権限なし）が collect を、結果をコミットする仕事（スクリプトは動かさない）が accept を使う。
どちらも、research/ の外、.md と .json 以外、リンク、大きすぎるファイル、多すぎるファイルは通さない。

    python tools/lab_files.py charts 受け取り元 出力先   チャートの画像（日付/コード.png の形の、本物の PNG）だけを出力先に写す
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

SUFFIXES = (".md", ".json")
MAX_BYTES = 2_000_000
MAX_FILES = 50


def allowed(rel: str, base: Path) -> bool:
    """rel は base からの相対の場所。research/ の下の、ふつうの .md か .json だけを通す。"""
    parts = Path(rel).parts
    if not parts or parts[0] != "research" or ".." in parts or Path(rel).is_absolute() or not rel.endswith(SUFFIXES):
        return False
    path = base / rel
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        return False
    return (base / "research").resolve() in path.resolve().parents


def copy_allowed(rels: list[str], src: Path, dst: Path) -> list[str]:
    done = []
    for rel in sorted(set(rels)):
        if len(done) >= MAX_FILES or not allowed(rel, src):
            if rel:
                print(f"通さない：{rel}")
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
        done.append(rel)
        print(f"通した：{rel}")
    return done


def collect(out: Path, repo: Path = Path(".")) -> list[str]:
    raw = subprocess.run(["git", "ls-files", "--modified", "--others", "--exclude-standard", "-z", "--", "research"],
                         cwd=repo, capture_output=True, check=True).stdout.decode("utf-8")
    return copy_allowed([p for p in raw.split("\0") if p], repo, out)


def accept(src: Path, repo: Path = Path(".")) -> list[str]:
    rels = [str(p.relative_to(src)) for p in src.rglob("*") if p.is_file() or p.is_symlink()]
    return copy_allowed(rels, src, repo)


CHART_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}/[0-9A-Z]{4,5}\.png$")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_CHART_BYTES = 1_000_000
MAX_CHARTS = 30


def charts(src: Path, dst: Path) -> list[str]:
    """チャートの画像だけを通す：名前が 日付/コード.png、中身が PNG、リンクでない、大きすぎない、多すぎない。"""
    done = []
    for path in sorted(p for p in src.rglob("*") if p.is_file() or p.is_symlink()):
        rel = path.relative_to(src).as_posix()
        ok = (len(done) < MAX_CHARTS and CHART_NAME.match(rel) and not path.is_symlink()
              and path.stat().st_size <= MAX_CHART_BYTES and path.read_bytes()[:8] == PNG_MAGIC)
        if not ok:
            print(f"通さない：{rel}")
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst / rel)
        done.append(rel)
        print(f"通した：{rel}")
    return done


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 3 and argv[0] == "charts":
        Path(argv[2]).mkdir(parents=True, exist_ok=True)
        print(f"{len(charts(Path(argv[1]), Path(argv[2])))} 件")
        return 0
    if len(argv) != 2 or argv[0] not in ("collect", "accept"):
        print(__doc__)
        return 2
    target = Path(argv[1])
    target.mkdir(parents=True, exist_ok=True)
    done = collect(target) if argv[0] == "collect" else accept(target)
    print(f"{len(done)} 件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
