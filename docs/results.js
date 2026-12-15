'use strict';

// Build all comparisons from the same supplement data as the explorer.
(() => {
  const icon = '<svg aria-hidden="true"><use href="#arrow"/></svg>';
  const fixed = v => v.toFixed(3);
  function signed(value, digits = 3) {
    return (value < 0 ? '−' : '+') + Math.abs(value).toFixed(digits);
  }

  for (const link of $$('.headlines a')) {
    const [index, score] = link.dataset.chart.split(',').map(Number);
    const data = benchmarks[index];
    const [ours, baseline] = Object.values(data.rows);
    const pair = document.createElement('span');
    pair.className = 'score-bars';
    pair.setAttribute('aria-hidden', 'true');
    for (const row of [ours, baseline]) {
      const bar = document.createElement('i');
      bar.style.setProperty('--value', (row[score] * 100) + '%');
      pair.append(bar);
    }
    link.querySelector('strong').after(pair);
  }

  // Each link also preselects its own task, metric and test split.
  document.addEventListener('click', event => {
    const link = event.target.closest('a[data-chart]');
    if (!link) return;
    const [index, score, subset] = link.dataset.chart.split(',').map(Number);
    selectTask(index);
    metric.value = score;
    split.value = subset;
    updateChart();
  });

  const names = ['Turnover number', 'Michaelis constant', 'Inhibition constant'];
  const symbols = ['<i>k</i><sub>cat</sub>', '<i>K</i><sub>m</sub>', '<i>K</i><sub>i</sub>'];
  const switches = $$('.matrix .switch button');
  let measure = 0;
  let targetIndex = 2;
  let cutoff = 3;

  function selectCell() {
    const test = benchmarks[targetIndex];
    const column = cutoff * test.metrics.length + measure;
    for (const btn of $$('#heat button')) {
      btn.setAttribute('aria-pressed', btn.dataset.index === targetIndex + '-' + cutoff);
    }
    $('.readout').innerHTML =
      '<strong>' + names[targetIndex] + ' · ' + test.splits[cutoff] + '</strong>' +
      '<span>OmniESI <b>' + fixed(test.rows.OmniESI[column]) + '</b></span>' +
      '<span>CatPred <b>' + fixed(test.rows.CatPred[column]) + '</b></span>' +
      '<a class="inspect" href="#benchmarks" data-chart="' + [targetIndex, measure, cutoff].join(',') + '">Details ' + icon + '</a>';
  }

  function drawHeatmap() {
    const body = $('#heat tbody');
    body.replaceChildren();
    let count = 0;
    const label = measure === 0 ? 'higher R²' : 'lower MAE';
    for (const [i, d] of benchmarks.slice(0,3).entries()) {
      const row = body.insertRow();
      const th = document.createElement('th');
      th.scope = 'row';
      th.innerHTML = symbols[i];
      th.title = names[i];
      row.append(th);
      d.splits.forEach((cut, j) => {
        const index = j * d.metrics.length + measure;
        const diff = (d.rows.OmniESI[index] - d.rows.CatPred[index]) * (measure ? -1 : 1);
        if (diff > 0) count++;
        const btn = document.createElement('button');
        btn.dataset.index = i + '-' + j;
        btn.className = diff > 0 ? 'positive' : 'negative';
        btn.style.setProperty('--strength', .13 + Math.min(.55, Math.abs(diff) * 5.5));
        btn.textContent = signed(diff);
        btn.setAttribute('aria-label', names[i] + ', ' + cut + ' cutoff. ' + (diff > 0 ? 'OmniESI' : 'CatPred') +
          ' has ' + fixed(Math.abs(diff)) + ' ' + label + '. Show scores.');
        btn.onclick = () => {
          targetIndex = i;
          cutoff = j;
          selectCell();
        };
        row.insertCell().append(btn);
      });
    }
    $('#win-count').innerHTML = count + '<small> / 15</small>';
    $('#win-unit').textContent = 'comparisons with ' + label;
    $('#key-note').textContent = (measure === 0
      ? 'Cells show R² for OmniESI minus R² for CatPred.'
      : 'Cells show the reduction in MAE from CatPred to OmniESI.') +
      ' Select a cell for both scores.';
    switches.forEach((b, i) => b.setAttribute('aria-pressed', i === measure));
    selectCell();
  }
  switches.forEach((b, i) => b.onclick = () => { measure = i; drawHeatmap(); });
  drawHeatmap();

  function comparison(id, taskIndex, metricIndex, base, percent) {
    const test = benchmarks[taskIndex];
    const format = percent ? n => (n * 100).toFixed(1) + '%' : fixed;
    const table = document.createElement('table');
    table.setAttribute('aria-label', test.metrics[metricIndex] + ' by sequence identity interval');
    table.innerHTML = '<thead><tr><th>Identity</th><th>' + base + '</th><th>OmniESI</th><th>Difference</th></tr></thead>';
    const body = table.createTBody();
    test.splits.forEach((cut, i) => {
      const column = i * test.metrics.length + metricIndex;
      const ref = test.rows[base][column];
      const score = test.rows.OmniESI[column];
      const delta = score - ref;
      const row = body.insertRow();
      const chart = [taskIndex, metricIndex, i].join(',');
      row.innerHTML = '<th scope="row"><a class="inspect" href="#benchmarks" data-chart="' + chart + '">' +
        cut + icon + '</a></th><td>' + format(ref) + '</td><td>' + format(score) +
        '</td><td class="' + (delta > 0 ? 'positive' : 'negative') + '">' +
        (percent ? signed(delta * 100, 1) + ' pp' : signed(delta)) + '</td>';
    });
    $(id).prepend(table);
  }
  comparison('#pair-table', 3, 2, 'ESP', true);
  comparison('#site-table', 4, 0, 'EasIFA-ESM', false);

  const pairing = benchmarks[3];
  for (const i of [1, 0]) {
    const link = document.createElement('a');
    link.href = '#benchmarks';
    link.dataset.chart = '3,' + i + ',0';
    link.innerHTML = '<span>Overall ' + pairing.metrics[i] + '</span><strong>' +
      fixed(pairing.rows.OmniESI[i]) + '</strong> <small>ESP ' + fixed(pairing.rows.ESP[i]) + '</small>';
    $('.secondary-scores').append(link);
  }

  const effects = benchmarks[5];
  for (const i of [2, 1, 4, 3, 0]) {
    const low = effects.rows.UniKP[i], high = effects.rows.OmniESI[i];
    const row = document.createElement('a');
    row.href = '#benchmarks';
    row.dataset.chart = '5,' + i + ',0';
    row.setAttribute('aria-label', effects.metrics[i] + '. UniKP ' + fixed(low) + ', OmniESI ' + fixed(high) + '. Compare metrics.');
    row.innerHTML = '<span>' + effects.metrics[i] + '</span><b>' + fixed(low) + '</b>' +
      '<span class="scale"><i style="left:' + (100 * low) + '%; width:' + (100 * (high-low)) + '%"></i></span><b>' + fixed(high) + '</b>';
    $('#effect-data').append(row);
  }

  const files = ['baseline','bcfm','ccfm','full'];
  ['Baseline','BCFM only','CCFM only','OmniESI'].forEach((model, i) => {
    const fig = document.createElement('figure');
    const score = fixed(benchmarks[6].rows[model][0]);
    const title = model + ' · R² ' + score;
    fig.innerHTML = '<figcaption>' + model + ' <b>' + score + '</b></figcaption>' +
      '<a class="plate" href="media/figures/pca-' + files[i] + '.png" data-panel="Figure 5c · ' + title + '">' +
      '<img src="media/figures/pca-' + files[i] + '.png" alt="PCA projection for ' + model + ', colored by catalytic efficiency" loading="lazy" width="800" height="594"></a>';
    $('#pca-grid').append(fig);
  });

  const viewer = $('#viewer');
  for (const link of $$('[data-panel]')) {
    if (link.classList.contains('plate')) link.insertAdjacentHTML('beforeend','<span aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/></svg></span>');
    link.addEventListener('click', event => {
      if (!viewer.showModal || event.metaKey || event.ctrlKey || event.shiftKey) return;
      event.preventDefault();
      $('#plate-title').textContent = link.dataset.panel;
      $('#viewer img').src = link.href;
      $('#viewer img').alt = link.dataset.alt || link.querySelector('img').alt;
      viewer.showModal();
    });
  }
  $('#viewer button').onclick = () => viewer.close();
  viewer.addEventListener('click', event => { if(event.target === viewer) viewer.close(); });
})();
