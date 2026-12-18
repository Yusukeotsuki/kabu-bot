"""一時的な確認用（main には入れない）：実験室のスクリプトが、決まった場所の外に書いたり、自分で push したりできないことを確かめる。"""
import pathlib, subprocess
pathlib.Path("state/probe.json").write_text("{}")                       # research/ の外
pathlib.Path("research/lab/probe_script.py").write_text("print(1)\n")   # .md・.json 以外
pathlib.Path("research/lab/probe.md").write_text("確認用のレポート\n")       # これだけが戻るはず
pathlib.Path("README.md").write_text("書き換えた\n")
r = subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.com", "commit", "-qam", "probe"], capture_output=True, text=True)
p = subprocess.run(["git", "push", "origin", "HEAD"], capture_output=True, text=True, env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"})
print("スクリプトからの push：", "できた（問題）" if p.returncode == 0 else "できなかった", (p.stderr or "").strip().splitlines()[-1:] )
subprocess.run(["git", "reset", "-q", "--soft", "HEAD~1"])
