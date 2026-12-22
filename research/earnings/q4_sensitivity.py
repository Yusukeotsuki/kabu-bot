"""研究007の事後診断。前年4Qの一時費用を戻すと予測方向が変わるか。"""
from fractions import Fraction as F

from research.earnings import q4_auto


def sensitivity(prev, known, addback):
    """前年4Q費用の足し戻し額（百万円）。利益の除去は負で指定する。"""
    base = q4_auto.forecast(prev, known)
    if base is None:
        return None
    prev_sales = prev["sales_actual"] - prev["sales9"]
    projected = known["sales_plan"] - known["sales9"]
    threshold = (base["company"] - base["seasonal"]) * F(prev_sales, projected)
    adjusted = q4_auto.forecast(dict(prev, op_actual=prev["op_actual"] + addback), known)
    return dict(company=base["company"], original=base["seasonal"],
                break_even=threshold, adjusted=adjusted["seasonal"])


if __name__ == "__main__":
    data = q4_auto.read()
    prior = data["7267", 2025]
    now = data["7267", 2026]
    available = {k: now[k] for k in ("standard", "sales9", "op9", "sales_plan", "op_plan")}
    # Honda 2025年3月期決算短信 p.11「会計上の見積りの変更」。四輪の引当金。
    result = sensitivity(prior, available, 127554)
    for name, value in result.items():
        print(name, round(float(value), 2))
    print("actual (scoring only)", now["op_actual"])
