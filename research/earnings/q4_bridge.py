"""2026年3月期の事後分解。元資料は q3_guidance.csv と q3_replication.csv の各期URL。"""
from math import isclose

# 3Q累計、同日通期計画、通期実績（売上高、営業利益。百万円）
DATA = {
    "6954": ((623312, 127704), (840700, 172900), (857831, 183763)),
    "8035": ((1731715, 419293), (2410000, 593000), (2443533, 624936)),
    "7974": ((1905883, 300393), (2250000, 370000), (2313051, 360117)),
}


def decompose(ytd, plan, actual):
    sales, profit = (p-y for p, y in zip(plan, ytd))
    realized, earned = (a-y for a, y in zip(actual, ytd))
    required, margin = profit/sales, earned/realized
    revenue_effect = (realized-sales)*required
    margin_effect = realized*(margin-required)
    if not isclose(revenue_effect+margin_effect, actual[1]-plan[1], abs_tol=1e-6):
        raise ValueError("差額が合わない")
    return (sales, profit, realized, earned, required, margin, revenue_effect, margin_effect)


if __name__ == "__main__":
    print("code Q4_sales_plan OP_plan Q4_sales_actual OP_actual required actual sales_effect margin_effect")
    for code, inputs in DATA.items():
        s, p, a, e, r, m, ds, dm = decompose(*inputs)
        print(code, s, p, a, e, f"{r:.2%} {m:.2%} {ds:.1f} {dm:.1f}")
