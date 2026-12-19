"""テクニカルの候補（口座 claude_tech の材料）が、実際の株価で作れるかを確かめる（動作の確認だけ。何も残さない）

Claude、2026-12-19。毎日の実行（`python -m kabu paper`）が出す `signals_tech/` と同じ関数（`kabu.runner.tech_doc`）を、最新の確定日で動かす。
    tools/lab.sh research/lab/tech_candidates_check.py
"""

from kabu import lab
from kabu.runner import load_config, settled_cutoff, tech_doc


def main():
    cfg = load_config()
    panel = lab.load(cfg, cutoff=settled_cutoff())
    codes = panel.codes("all")
    doc = tech_doc(cfg, panel.closes, panel.volumes, codes, panel.names, panel.themes, None)
    print(f"{doc['date']}：条件に当たった {doc['fired']} 銘柄のうち、候補 {len(doc['candidates'])} 件")
    for c in doc["candidates"]:
        print(f"- {c['code']} {c['name']}：{'、'.join(c['signals'])}")
    print(f"材料の文字数：{len(doc['materials_md'])}")
    print(doc["materials_md"][:1500])


if __name__ == "__main__":
    main()
