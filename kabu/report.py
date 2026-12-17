"""成績レポート（1ファイルのHTML）。数値はすべて計算結果のJSONから描く。"""

from __future__ import annotations

import json
from pathlib import Path

_TEMPLATE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>日本株 模擬売買レポート</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff;
  --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600;
  --series-5: #8e5bd0; --series-6: #d6336c; --series-7: #5c6b7a;
  --warn-bg: #fff4d6; --warn-ink: #5c4300;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #a17be0; --series-6: #e85d8a; --series-7: #8b98a5;
    --warn-bg: #3a2f10; --warn-ink: #f6dc9a;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919;
  --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #a17be0; --series-6: #e85d8a; --series-7: #8b98a5;
  --warn-bg: #3a2f10; --warn-ink: #f6dc9a;
}
* { box-sizing: border-box; }
html, body { margin: 0; }
body.viz-root {
  background: var(--page); color: var(--text-primary);
  font-family: system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
  font-size: 15px; line-height: 1.6;
}
main { max-width: 960px; margin: 0 auto; padding: 28px 20px 56px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 12px; }
.sub { color: var(--text-secondary); margin: 0 0 20px; font-size: 14px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px;
        padding: 18px 20px; margin: 0 0 16px; }
.warn { background: var(--warn-bg); color: var(--warn-ink); border-radius: 10px;
        padding: 10px 14px; margin: 0 0 16px; font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 0 0 8px;
          color: var(--text-secondary); font-size: 13px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.key { display: inline-block; width: 18px; height: 0; border-top: 2px solid; }
.key.dash { border-top: 2px dashed var(--text-secondary); }
.chart-wrap { position: relative; }
svg { display: block; width: 100%; height: auto; }
svg text { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
.tip { position: absolute; pointer-events: none; display: none; min-width: 200px;
       background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px;
       padding: 8px 10px; font-size: 13px; box-shadow: 0 4px 14px rgba(0,0,0,0.12); }
.tip .d { color: var(--text-secondary); margin-bottom: 4px; }
.tip .r { display: flex; align-items: center; gap: 6px; }
.tip .r b { margin-left: auto; padding-left: 12px; font-variant-numeric: tabular-nums; }
.tip .r .n { color: var(--text-secondary); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--grid);
         white-space: nowrap; font-variant-numeric: tabular-nums; }
th { color: var(--text-secondary); font-weight: 500; }
th:first-child, td:first-child { text-align: left; }
tr:last-child td { border-bottom: 0; }
td .key { margin-right: 8px; vertical-align: middle; }
td .note { color: var(--text-secondary); font-size: 12px; padding-left: 26px; }
th, td { padding-left: 8px; padding-right: 8px; }
ul { margin: 0; padding-left: 20px; }
li { margin: 2px 0; }
.muted { color: var(--text-secondary); }
</style>
</head>
<body class="viz-root">
<main>
  <h1 id="title"></h1>
  <p class="sub" id="sub"></p>
  <div class="warn" id="warn" hidden></div>

  <section class="card">
    <h2 id="chart-title"></h2>
    <div class="legend" id="legend"></div>
    <div class="chart-wrap" id="wrap">
      <svg id="chart" viewBox="0 0 900 360" role="img"></svg>
      <div class="tip" id="tip"></div>
    </div>
  </section>

  <section class="card">
    <h2>成績</h2>
    <div class="scroll"><table id="metrics"></table></div>
  </section>

  <section class="card" id="holdings-card" hidden>
    <h2>いま持っている銘柄と、次の営業日の注文</h2>
    <div id="holdings"></div>
  </section>

  <section class="card" id="issues-card" hidden>
    <h2>データの確認</h2>
    <ul id="issues"></ul>
  </section>

  <section class="card">
    <h2>計算の前提</h2>
    <ul id="assumptions"></ul>
  </section>

  <section class="card">
    <h2>読むときの注意</h2>
    <ul>
      <li>銘柄リストは現在の大型株から選んでいます。過去に上場廃止や低迷で外れた銘柄が入っていないため、過去の成績は実際より良く出やすくなります。</li>
      <li>株価は分割と配当を調整した値です。昔の日付では実際の株価より低くなるため、当時は高くて100株を買えなかった銘柄を、買えたものとして計算している場合があります。</li>
      <li>税金は入っていません。配当は、株価の調整を通じておおむね反映されています（戦略にも基準にも同じ扱いです）。</li>
      <li>ここにある戦略は仕組みの動作確認用の基本形です。過去に良く見えても、将来の利益は保証されません。</li>
    </ul>
  </section>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  const R = JSON.parse(document.getElementById('data').textContent);
  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
  const NS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  const pct = (x) => x == null ? '–' : Math.abs(x) < 0.0005 ? '0.0%' : (x > 0 ? '+' : '') + (x * 100).toFixed(1) + '%';
  const yen = (x) => Math.round(x).toLocaleString('ja-JP') + '円';
  const man = (x) => (x / 10000).toLocaleString('ja-JP', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + '万円';

  const isPaper = R.mode === 'paper';
  $('title').textContent = isPaper ? '日本株 模擬売買レポート（日々の模擬売買）' : '日本株 模擬売買レポート（過去データでの検証）';
  $('sub').textContent = R.period[0] + ' 〜 ' + R.period[1] + '　／　データ: ' + R.data_label + '　／　対象 ' + R.universe_size + '銘柄';
  if (R.is_synthetic) {
    $('warn').hidden = false;
    $('warn').textContent = 'これは合成データでの動作確認です。株価は乱数で作ったもので、成績として読むことはできません。';
  }
  $('chart-title').textContent = '資産の推移' + (R.is_synthetic ? '（合成データ）' : '');

  // ---- 系列 ----
  const dates = R.benchmark.history.map(h => h[0]);
  const idx = new Map(dates.map((d, i) => [d, i]));
  const align = (hist) => { const a = new Array(dates.length).fill(null); hist.forEach(h => { const i = idx.get(h[0]); if (i != null) a[i] = h[1]; }); return a; };
  const series = R.strategies.map((s, i) => ({ label: s.label, color: 'var(--series-' + (i + 1) + ')', dash: false, v: align(s.history), m: s.metrics, s: s }));
  series.push({ label: R.benchmark.label, color: 'var(--text-secondary)', dash: true, v: align(R.benchmark.history), m: R.benchmark.metrics, s: null });
  if (R.benchmark_equal) series.push({ label: R.benchmark_equal.label, color: 'var(--series-7)', dash: false, v: align(R.benchmark_equal.history), m: R.benchmark_equal.metrics, s: null });

  // ---- 凡例 ----
  series.forEach(se => {
    const item = el('span');
    const k = el('i', null, 'key' + (se.dash ? ' dash' : ''));
    if (!se.dash) k.style.borderTopColor = se.color;
    item.append(k, el('span', se.label));
    $('legend').append(item);
  });

  // ---- 折れ線グラフ ----
  const W = 900, H = 360, M = { l: 60, r: 16, t: 12, b: 30 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;
  const all = series.flatMap(se => se.v.filter(v => v != null)).map(v => v / 10000);
  let lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
  if (hi - lo < 1) { lo -= 1; hi += 1; }
  const rough = (hi - lo) / 5, mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= rough);
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  const n = dates.length;
  const X = (i) => M.l + (n === 1 ? pw / 2 : pw * i / (n - 1));
  const Y = (v) => M.t + ph * (1 - (v / 10000 - lo) / (hi - lo));
  const svg = $('chart');
  svg.setAttribute('aria-label', '各戦略と基準の資産推移の折れ線グラフ。数値は下の成績表にあります。');

  for (let t = lo; t <= hi + 1e-9; t += step) {
    const y = Y(t * 10000);
    svg.append(svgEl('line', { x1: M.l, x2: W - M.r, y1: y, y2: y, stroke: 'var(--grid)', 'stroke-width': 1 }));
    const tx = svgEl('text', { x: M.l - 8, y: y + 4, 'text-anchor': 'end' });
    tx.textContent = (Math.round(t * 10) / 10).toLocaleString('ja-JP') + '万';
    svg.append(tx);
  }
  svg.append(svgEl('line', { x1: M.l, x2: W - M.r, y1: M.t + ph, y2: M.t + ph, stroke: 'var(--axis)', 'stroke-width': 1 }));

  // 横軸の目盛り：長期は年、短期は月または日
  const ticks = [];
  const spanYears = n / 245;
  for (let i = 0; i < n; i++) {
    const d = dates[i], p = i ? dates[i - 1] : null;
    if (spanYears >= 1.5) { if (!p || p.slice(0, 4) !== d.slice(0, 4)) ticks.push([i, d.slice(0, 4) + '年']); }
    else if (n > 45) { if (!p || p.slice(0, 7) !== d.slice(0, 7)) ticks.push([i, Number(d.slice(5, 7)) + '月']); }
  }
  if (n <= 45) { const k = Math.max(1, Math.ceil(n / 6)); for (let i = 0; i < n; i += k) ticks.push([i, Number(dates[i].slice(5, 7)) + '/' + Number(dates[i].slice(8, 10))]); }
  let lastX = -1e9;
  ticks.forEach(([i, label]) => {
    const x = X(i);
    if (x - lastX < 44 || x > W - M.r - 14) return;
    lastX = x;
    const tx = svgEl('text', { x: x, y: H - 10, 'text-anchor': 'middle' });
    tx.textContent = label; svg.append(tx);
  });

  // 基準を先に、戦略の線をその上に描く
  series.slice().reverse().forEach(se => {
    let d = '', pen = false, count = 0, last = null;
    se.v.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; count++; last = i; });
    if (count > 1) svg.append(svgEl('path', { d: d, fill: 'none', stroke: se.color, 'stroke-width': se.dash ? 1.5 : 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'stroke-dasharray': se.dash ? '6 4' : 'none' }));
    else if (count === 1) svg.append(svgEl('circle', { cx: X(last), cy: Y(se.v[last]), r: 4, fill: se.color, stroke: 'var(--surface-1)', 'stroke-width': 2 }));
  });

  // ---- ホバー ----
  const cross = svgEl('line', { y1: M.t, y2: M.t + ph, stroke: 'var(--axis)', 'stroke-width': 1, visibility: 'hidden' });
  svg.append(cross);
  const dots = series.map(se => { const c = svgEl('circle', { r: 4, fill: se.color, stroke: 'var(--surface-1)', 'stroke-width': 2, visibility: 'hidden' }); svg.append(c); return c; });
  const hit = svgEl('rect', { x: M.l, y: M.t, width: pw, height: ph, fill: 'transparent', tabindex: 0 });
  svg.append(hit);
  const tip = $('tip'), wrap = $('wrap');
  function show(i) {
    const x = X(i);
    cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
    tip.replaceChildren(el('div', dates[i], 'd'));
    series.forEach((se, k) => {
      const v = se.v[i];
      if (v == null) { dots[k].setAttribute('visibility', 'hidden'); return; }
      dots[k].setAttribute('cx', x); dots[k].setAttribute('cy', Y(v)); dots[k].setAttribute('visibility', 'visible');
      const row = el('div', null, 'r');
      const key = el('i', null, 'key' + (se.dash ? ' dash' : '')); if (!se.dash) key.style.borderTopColor = se.color;
      row.append(key, el('span', se.label, 'n'), el('b', man(v)));
      tip.append(row);
    });
    tip.style.display = 'block';
    const scale = wrap.clientWidth / W, px = x * scale, tw = tip.offsetWidth;
    tip.style.left = Math.max(0, Math.min(wrap.clientWidth - tw, px + (px > wrap.clientWidth / 2 ? -tw - 12 : 12))) + 'px';
    tip.style.top = (M.t * scale + 4) + 'px';
  }
  function hide() { cross.setAttribute('visibility', 'hidden'); dots.forEach(c => c.setAttribute('visibility', 'hidden')); tip.style.display = 'none'; }
  let cur = n - 1;
  hit.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width;
    cur = n === 1 ? 0 : Math.max(0, Math.min(n - 1, Math.round((x - M.l) / pw * (n - 1))));
    show(cur);
  });
  hit.addEventListener('pointerleave', hide);
  hit.addEventListener('focus', () => show(cur));
  hit.addEventListener('blur', hide);
  hit.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') cur = Math.max(0, cur - 1); else if (e.key === 'ArrowRight') cur = Math.min(n - 1, cur + 1); else return;
    e.preventDefault(); show(cur);
  });

  // ---- 成績表 ----
  const head = el('tr');
  ['', '最終資産', '損益率', '年率', '最大下落', 'シャープ', '売買回数', '勝率', 'コスト合計'].forEach(h => head.append(el('th', h)));
  const thead = el('thead'); thead.append(head);
  const tbody = el('tbody');
  series.forEach(se => {
    const m = se.m, tr = el('tr'), first = el('td');
    const key = el('i', null, 'key' + (se.dash ? ' dash' : '')); if (!se.dash) key.style.borderTopColor = se.color;
    first.append(key, el('span', se.label));
    if (se.s && se.s.halted_on) first.append(el('div', se.s.halted_on + ' に損失上限で停止', 'note'));
    tr.append(first, el('td', yen(m.final_equity)), el('td', pct(m.total_return)), el('td', pct(m.cagr)),
      el('td', pct(-m.max_drawdown)), el('td', m.sharpe == null ? '–' : m.sharpe.toFixed(2)),
      el('td', se.s ? String(m.n_trades) : '–'), el('td', m.win_rate == null ? '–' : (m.win_rate * 100).toFixed(0) + '%'),
      el('td', se.s ? yen(m.costs_paid) : '–'));
    tbody.append(tr);
  });
  $('metrics').append(thead, tbody);

  // ---- 保有と注文（日々の模擬売買のみ） ----
  if (isPaper) {
    $('holdings-card').hidden = false;
    R.strategies.forEach(s => {
      const box = el('p');
      box.append(el('b', s.label), document.createElement('br'));
      const pos = s.positions.length ? s.positions.map(p => p.code + ' ' + p.name + ' ' + p.shares + '株').join('、') : 'なし';
      box.append(el('span', '保有: ' + pos), document.createElement('br'));
      const buy = s.pending_buys.length ? s.pending_buys.join('、') : 'なし', sell = s.pending_sells.length ? s.pending_sells.join('、') : 'なし';
      box.append(el('span', '次の営業日に買う: ' + buy + '　／　売る: ' + sell, 'muted'));
      $('holdings').append(box);
    });
  }

  // ---- データの確認 ----
  if (R.data_issues) {
    const D = R.data_issues, list = $('issues');
    $('issues-card').hidden = false;
    D.masked.forEach(m => list.append(el('li', m.code + ' ' + (m.name || '') + '：値幅制限を超える動きがあった ' + m.days.join('、') + ' を欠損として扱いました（値は補っていません）')));
    D.excluded.forEach(m => list.append(el('li', m.code + ' ' + (m.name || '') + '：元に戻らない異常な動きがあったため、対象から外しました')));
    (D.missing || []).forEach(c => list.append(el('li', c + '：株価を取得できませんでした')));
    if (!list.children.length) list.append(el('li', '値幅制限を超える動きや、取得できなかった銘柄はありませんでした'));
  }

  // ---- 前提 ----
  const A = R.assumptions;
  [
    '元手 ' + yen(A.initial_cash) + '、売買は ' + A.lot_size + '株単位',
    '注文は、決めた日の翌営業日の始値で約定',
    '手数料 片道 ' + (A.commission_bps / 100).toFixed(2) + '%、約定のずれ 片道 ' + (A.slippage_bps / 100).toFixed(2) + '%',
    '同時に持つのは最大 ' + A.max_positions + '銘柄',
    '資産が最高値から ' + (A.max_drawdown_stop * 100).toFixed(0) + '% 減ったら全て売って停止',
  ].forEach(t => $('assumptions').append(el('li', t)));
})();
</script>
</body>
</html>
"""


def write_report(result: dict, path: str | Path) -> Path:
    payload = json.dumps(result, ensure_ascii=False).replace("</", "<\\/")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    return path
