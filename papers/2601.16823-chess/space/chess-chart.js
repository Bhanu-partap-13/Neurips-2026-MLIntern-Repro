(() => {
  const svg = document.getElementById('chess-chart');
  const reading = document.getElementById('chess-chart-reading');
  const buttons = [...document.querySelectorAll('[data-model]')];
  if (!svg || !reading || !buttons.length) return;
  const data = {
    gpt: { name: 'GPT-5', rates: [2.6, 28.8, 70.0], counts: [13, 144, 350] },
    claude: { name: 'Claude Opus 4.6', rates: [2.2, 17.0, 72.0], counts: [11, 85, 360] },
    gemini: { name: 'Gemini 3 Flash', rates: [0.2, 8.2, 51.6], counts: [1, 41, 258] }
  };
  const labels = ['Familiar', 'New', 'Unusual'];
  const colors = ['#80b9ff', '#a7c9ff', '#ffad71'];
  let current = 'gpt';
  function render() {
    const row = data[current];
    let html = `<title id="chess-chart-title">${row.name} illegal move rates</title><desc id="chess-chart-desc">Familiar ${row.rates[0]} percent, new ${row.rates[1]} percent, unusual ${row.rates[2]} percent; 500 saved moves per group.</desc><rect width="760" height="310" rx="8" fill="#181a20"/>`;
    for (const tick of [0, 20, 40, 60, 80]) {
      const yy = 242 - tick * 2.55;
      html += `<line x1="62" x2="720" y1="${yy}" y2="${yy}" stroke="#414650"/><text x="52" y="${yy+5}" text-anchor="end" fill="#cbd2dc" font-size="15">${tick}%</text>`;
    }
    row.rates.forEach((rate, i) => {
      const xx = 125 + i * 224, height = rate * 2.55, yy = 242 - height;
      html += `<rect x="${xx}" y="${yy}" width="105" height="${Math.max(height, 2)}" rx="4" fill="${colors[i]}"><title>${labels[i]}: ${row.counts[i]} of 500 illegal moves</title></rect><text x="${xx+52}" y="${Math.max(yy-10,23)}" text-anchor="middle" fill="#f3f6fb" font-size="18" font-weight="bold">${rate.toFixed(1)}%</text><text x="${xx+52}" y="275" text-anchor="middle" fill="#dbe3ee" font-size="16">${labels[i]}</text>`;
    });
    svg.innerHTML = html;
    reading.innerHTML = `<strong>${row.name}:</strong> illegal moves rose from <strong>${row.counts[0]} of 500</strong> familiar positions to <strong>${row.counts[2]} of 500</strong> unusual positions, a <strong>${(row.rates[2]-row.rates[0]).toFixed(1)} percentage-point</strong> increase.`;
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.model === current)));
  }
  buttons.forEach((button, index) => {
    button.addEventListener('click', () => { current = button.dataset.model; render(); });
    button.addEventListener('keydown', e => {
      if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      const next = (index + (['ArrowRight','ArrowDown'].includes(e.key) ? 1 : -1) + buttons.length) % buttons.length;
      buttons[next].click();
      buttons[next].focus();
    });
  });
  render();
})();
