// The interactive curves of the RayCrafter HTML report (see raycrafter/report/charts.py). Each
// <div class="chart"> holds the data of one plot as JSON; this draws it as SVG at the width the
// card has (so the type is the same size in every plot), with
//   - a read-out on hover: each series at the point nearest the pointer along the independent axis,
//   - a legend whose entries hide and show a series,
//   - a drag-box zoom, undone by a double-click or the "Reset zoom" button,
//   - a CSV download of the data.
// No library: about 300 lines.
(() => {
  const SVG = 'http://www.w3.org/2000/svg';
  const DASHES = { solid: '', dashed: '6 4', dotted: '2 3', dashdot: '7 3 2 3' };
  const MARGIN = { top: 10, right: 16, bottom: 42, left: 56 };
  const MIN_DRAG_PX = 6;
  let chartCount = 0;

  function svgElement(name, attributes, parent) {
    const element = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes || {})) element.setAttribute(key, value);
    if (parent) parent.appendChild(element);
    return element;
  }

  function htmlElement(name, className, parent, text) {
    const element = document.createElement(name);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    if (parent) parent.appendChild(element);
    return element;
  }

  // "Nice" tick values: steps of 1, 2 or 5 times a power of ten.
  function ticksOf(low, high, count) {
    const span = high - low;
    if (!(span > 0)) return [low];
    const rough = span / count;
    const power = Math.pow(10, Math.floor(Math.log10(rough)));
    const step = [1, 2, 5, 10].map(m => m * power).find(s => s >= rough);
    const ticks = [];
    for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-9; v += step) {
      ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    }
    return ticks;
  }

  // A number as a short string: at most 4 significant digits, no trailing zeros.
  function format(value) {
    if (value === null || value === undefined || !isFinite(value)) return '–';
    if (value === 0) return '0';
    const size = Math.abs(value);
    if (size >= 1e5 || size < 1e-3) return value.toExponential(2).replace('e+', 'e');
    return String(Number(value.toPrecision(4)));
  }

  // Tick labels at one precision, so that a column of ticks lines up.
  function tickLabels(ticks) {
    if (ticks.length < 2) return ticks.map(format);
    const step = Math.abs(ticks[1] - ticks[0]);
    const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
    return ticks.map(v => (Math.abs(v) >= 1e5 ? v.toExponential(1).replace('e+', 'e') : v.toFixed(decimals)));
  }

  function markerPath(kind, x, y, size) {
    const s = size;
    switch (kind) {
      case 'square': return `M${x - s},${y - s}h${2 * s}v${2 * s}h${-2 * s}z`;
      case 'triangle': return `M${x},${y - s * 1.2}L${x + s * 1.1},${y + s * 0.8}L${x - s * 1.1},${y + s * 0.8}z`;
      case 'triangle_down': return `M${x},${y + s * 1.2}L${x + s * 1.1},${y - s * 0.8}L${x - s * 1.1},${y - s * 0.8}z`;
      case 'diamond': return `M${x},${y - s * 1.3}L${x + s * 1.3},${y}L${x},${y + s * 1.3}L${x - s * 1.3},${y}z`;
      default: return `M${x - s},${y}a${s},${s} 0 1,0 ${2 * s},0a${s},${s} 0 1,0 ${-2 * s},0`;
    }
  }

  class Chart {
    constructor(container, spec) {
      this.spec = spec;
      this.container = container;
      this.id = ++chartCount;
      this.zoom = null;                                    // {x: [lo, hi], y: [lo, hi]} or null
      this.hidden = new Set();                             // names of hidden legend entries
      container.replaceChildren();
      container.classList.add('chart-ready');
      const head = htmlElement('div', 'chart-head', container);
      this.legend = htmlElement('div', 'chart-legend', head);
      this.toolbar = htmlElement('div', 'chart-tools', head);
      this.frame = htmlElement('div', 'chart-frame', container);
      this.tip = htmlElement('div', 'chart-tip', this.frame);
      this.tip.hidden = true;
      this.buildLegend();
      this.buildTools();
      this.draw();
      // Redrawn in the next frame, not inside the observer: a redraw changes the card's height,
      // which may change the width of others, and WebKit reports such a loop as an error.
      let pending = false;
      new ResizeObserver(() => {
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => {
          pending = false;
          if (container.clientWidth !== this.width) this.draw();  // not for its own height change
        });
      }).observe(container);
    }

    ranges() {
      return this.zoom || { x: this.spec.x_range, y: this.spec.y_range };
    }

    // Legend entries: the labelled series, then the labelled reference lines.
    entries() {
      // A curve drawn in parts (partly dashed) has one entry, which hides them all
      const items = this.spec.series
        .filter((s, i, all) => s.label && all.findIndex(o => o.label === s.label) === i)
        .map(s => ({ ...s, kind: 'series' }));
      for (const r of this.spec.references.filter(r => r.label)) items.push({ ...r, kind: 'reference' });
      return items;
    }

    buildLegend() {
      this.legend.replaceChildren();
      for (const entry of this.entries()) {
        const button = htmlElement('button', 'legend-entry', this.legend);
        button.type = 'button';
        button.setAttribute('aria-pressed', 'true');
        button.title = 'Click to hide or show';
        const swatch = svgElement('svg', { width: 22, height: 10, 'aria-hidden': 'true' }, button);
        svgElement('line', {
          x1: 1, x2: 21, y1: 5, y2: 5, stroke: entry.colour, 'stroke-width': Math.min(entry.width, 3),
          'stroke-dasharray': DASHES[entry.style] || '', 'stroke-linecap': 'round',
        }, swatch);
        if (entry.marker) svgElement('path', { d: markerPath(entry.marker, 11, 5, 2.6), fill: entry.colour }, swatch);
        htmlElement('span', '', button, entry.label);
        button.addEventListener('click', () => {
          const off = !this.hidden.has(entry.label);
          if (off) this.hidden.add(entry.label); else this.hidden.delete(entry.label);
          button.setAttribute('aria-pressed', String(!off));
          this.draw();
        });
      }
    }

    buildTools() {
      this.resetButton = htmlElement('button', 'chart-tool', this.toolbar, 'Reset zoom');
      this.resetButton.type = 'button';
      this.resetButton.hidden = true;
      this.resetButton.addEventListener('click', () => this.setZoom(null));
      const csv = htmlElement('button', 'chart-tool', this.toolbar, 'CSV');
      csv.type = 'button';
      csv.title = 'Download the plotted numbers';
      csv.addEventListener('click', () => this.download());
    }

    setZoom(zoom) {
      this.zoom = zoom;
      this.resetButton.hidden = !zoom;
      this.draw();
    }

    download() {
      const spec = this.spec;
      const quote = text => '"' + String(text).replace(/"/g, '""') + '"';
      const rows = [['series', spec.x_label, spec.y_label].map(quote).join(',')];
      for (const series of spec.series) {
        series.x.forEach((x, i) => rows.push([quote(series.label || 'data'), x ?? '', series.y[i] ?? ''].join(',')));
      }
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([rows.join('\n') + '\n'], { type: 'text/csv' }));
      link.download = (spec.name || 'plot') + '.csv';
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }

    draw() {
      const width = Math.max(this.container.clientWidth, 120);
      const height = Math.round(Math.max(150, Math.min(this.spec.max_height || 560, width * this.spec.aspect)));
      this.width = width;
      this.height = height;
      const { x: xRange, y: yRange } = this.ranges();
      const plot = {
        left: MARGIN.left, top: MARGIN.top,
        right: width - MARGIN.right, bottom: height - MARGIN.bottom,
      };
      this.plot = plot;
      const xScale = v => plot.left + (v - xRange[0]) / (xRange[1] - xRange[0]) * (plot.right - plot.left);
      const yScale = v => plot.bottom - (v - yRange[0]) / (yRange[1] - yRange[0]) * (plot.bottom - plot.top);
      this.xScale = xScale;
      this.yScale = yScale;

      this.pinned = false;
      this.frame.querySelector('svg')?.remove();
      const svg = svgElement('svg', {
        width, height, viewBox: `0 0 ${width} ${height}`, role: 'img',
        'aria-label': `${this.spec.y_label} against ${this.spec.x_label}`,
      });
      this.frame.insertBefore(svg, this.tip);
      this.svg = svg;
      const clipId = `chart-clip-${this.id}`;
      const defs = svgElement('defs', {}, svg);
      svgElement('rect', { x: plot.left, y: plot.top, width: plot.right - plot.left, height: plot.bottom - plot.top },
        svgElement('clipPath', { id: clipId }, defs));

      // Grid, ticks and labels.
      const xTicks = ticksOf(xRange[0], xRange[1], Math.max(3, Math.floor((plot.right - plot.left) / 62)));
      const yTicks = ticksOf(yRange[0], yRange[1], Math.max(3, Math.floor((plot.bottom - plot.top) / 45)));
      const grid = svgElement('g', { class: 'chart-grid' }, svg);
      const text = svgElement('g', { class: 'chart-text' }, svg);
      const xLabels = tickLabels(xTicks), yLabels = tickLabels(yTicks);
      xTicks.forEach((v, i) => {
        const x = xScale(v);
        svgElement('line', { x1: x, x2: x, y1: plot.top, y2: plot.bottom }, grid);
        svgElement('text', { x, y: plot.bottom + 16, 'text-anchor': 'middle' }, text).textContent = xLabels[i];
      });
      yTicks.forEach((v, i) => {
        const y = yScale(v);
        svgElement('line', { x1: plot.left, x2: plot.right, y1: y, y2: y }, grid);
        svgElement('text', { x: plot.left - 7, y: y + 4, 'text-anchor': 'end' }, text).textContent = yLabels[i];
      });
      svgElement('line', { class: 'chart-axis', x1: plot.left, x2: plot.right, y1: plot.bottom, y2: plot.bottom }, svg);
      svgElement('line', { class: 'chart-axis', x1: plot.left, x2: plot.left, y1: plot.top, y2: plot.bottom }, svg);
      svgElement('text', { class: 'chart-label', x: (plot.left + plot.right) / 2, y: height - 6, 'text-anchor': 'middle' }, svg)
        .textContent = this.spec.x_label;
      const yLabel = svgElement('text', { class: 'chart-label', 'text-anchor': 'middle',
        transform: `translate(13,${(plot.top + plot.bottom) / 2}) rotate(-90)` }, svg);
      yLabel.textContent = this.spec.y_label;

      // Reference lines, then the series, clipped to the plot.
      const body = svgElement('g', { 'clip-path': `url(#${clipId})` }, svg);
      for (const ref of this.spec.references) {
        if (ref.value === null || this.hidden.has(ref.label)) continue;
        const attributes = ref.vertical
          ? { x1: xScale(ref.value), x2: xScale(ref.value), y1: plot.top, y2: plot.bottom }
          : { x1: plot.left, x2: plot.right, y1: yScale(ref.value), y2: yScale(ref.value) };
        svgElement('line', { ...attributes, stroke: ref.colour, 'stroke-width': ref.width,
          'stroke-dasharray': DASHES[ref.style] || '' }, body);
      }
      for (const series of this.spec.series) {
        if (this.hidden.has(series.label)) continue;
        this.drawSeries(body, series, xScale, yScale);
      }
      this.cursor = svgElement('g', { class: 'chart-cursor', 'pointer-events': 'none' }, svg);
      this.selection = svgElement('rect', { class: 'chart-selection', hidden: 'hidden' }, svg);
      this.listen(svg);
    }

    drawSeries(parent, series, xScale, yScale) {
      let path = '', pen = false;
      series.x.forEach((x, i) => {
        const y = series.y[i];
        if (x === null || y === null) { pen = false; return; }
        path += `${pen ? 'L' : 'M'}${xScale(x).toFixed(1)},${yScale(y).toFixed(1)}`;
        pen = true;
      });
      svgElement('path', {
        d: path, fill: 'none', stroke: series.colour, 'stroke-width': series.width,
        'stroke-dasharray': DASHES[series.style] || '', 'stroke-linejoin': 'round',
      }, parent);
      if (!series.marker) return;
      const markers = svgElement('g', { fill: series.colour, stroke: series.colour, 'stroke-width': 1.2 }, parent);
      series.x.forEach((x, i) => {
        const y = series.y[i];
        if (x === null || y === null) return;
        const open = series.hollow && series.hollow[i];
        svgElement('path', { d: markerPath(series.marker, xScale(x), yScale(y), 3),
          fill: open ? 'var(--chart-surface, #fff)' : series.colour }, markers);
      });
    }

    // Pointer handling: hover read-out, and a drag to zoom to a box.
    listen(svg) {
      const plot = this.plot;
      let drag = null;
      const local = event => {
        const box = svg.getBoundingClientRect();
        return [event.clientX - box.left, event.clientY - box.top];
      };
      const inside = (x, y) => x >= plot.left && x <= plot.right && y >= plot.top && y <= plot.bottom;
      svg.addEventListener('pointermove', event => {
        const [x, y] = local(event);
        if (drag) {
          drag.to = [Math.max(plot.left, Math.min(plot.right, x)), Math.max(plot.top, Math.min(plot.bottom, y))];
          this.showSelection(drag);
          return;
        }
        if (this.pinned) return;
        if (inside(x, y)) this.hover(x, y); else this.clearHover();
      });
      svg.addEventListener('pointerleave', () => { if (!drag && !this.pinned) this.clearHover(); });
      svg.addEventListener('pointerdown', event => {
        const [x, y] = local(event);
        if (event.button !== 0 || !inside(x, y)) return;
        drag = { from: [x, y], to: [x, y], wasPinned: this.pinned };
        svg.setPointerCapture(event.pointerId);
        this.pinned = false;
        this.clearHover();
      });
      svg.addEventListener('pointerup', () => {
        if (!drag) return;
        const finished = drag;
        drag = null;
        this.selection.setAttribute('hidden', 'hidden');
        if (this.zoomToBox(finished)) return;
        // A click that was not a drag keeps the read-out where it is; the next click frees it.
        this.pinned = !finished.wasPinned;
        if (this.pinned) this.hover(...finished.from);
      });
      svg.addEventListener('dblclick', () => this.setZoom(null));
    }

    showSelection(drag) {
      const [x0, y0] = drag.from, [x1, y1] = drag.to;
      this.selection.removeAttribute('hidden');
      this.selection.setAttribute('x', Math.min(x0, x1));
      this.selection.setAttribute('y', Math.min(y0, y1));
      this.selection.setAttribute('width', Math.abs(x1 - x0));
      this.selection.setAttribute('height', Math.abs(y1 - y0));
    }

    // A box drawn wide and tall zooms both axes; one thin in a direction zooms the other only.
    zoomToBox(drag) {
      const [x0, y0] = drag.from, [x1, y1] = drag.to;
      const wide = Math.abs(x1 - x0) >= MIN_DRAG_PX, tall = Math.abs(y1 - y0) >= MIN_DRAG_PX;
      if (!wide && !tall) return false;
      const { x: xRange, y: yRange } = this.ranges();
      const plot = this.plot;
      const xValue = px => xRange[0] + (px - plot.left) / (plot.right - plot.left) * (xRange[1] - xRange[0]);
      const yValue = py => yRange[0] + (plot.bottom - py) / (plot.bottom - plot.top) * (yRange[1] - yRange[0]);
      this.setZoom({
        x: wide ? [xValue(Math.min(x0, x1)), xValue(Math.max(x0, x1))] : xRange,
        y: tall ? [yValue(Math.max(y0, y1)), yValue(Math.min(y0, y1))] : yRange,
      });
      return true;
    }

    clearHover() {
      this.cursor.replaceChildren();
      this.tip.hidden = true;
    }

    // For every visible series the point nearest the pointer along the independent axis.
    hover(px, py) {
      const { x: xRange, y: yRange } = this.ranges();
      const plot = this.plot;
      const alongX = this.spec.independent === 'x';
      const pointer = alongX
        ? xRange[0] + (px - plot.left) / (plot.right - plot.left) * (xRange[1] - xRange[0])
        : yRange[0] + (plot.bottom - py) / (plot.bottom - plot.top) * (yRange[1] - yRange[0]);
      const found = [];
      for (const series of this.spec.series) {
        if (series.silent || this.hidden.has(series.label)) continue;
        const along = alongX ? series.x : series.y, across = alongX ? series.y : series.x;
        let best = -1, bestDistance = Infinity;
        along.forEach((v, i) => {
          if (v === null || across[i] === null) return;
          const distance = Math.abs(v - pointer);
          if (distance < bestDistance) { bestDistance = distance; best = i; }
        });
        if (best >= 0) found.push({ series, x: series.x[best], y: series.y[best], index: best, distance: bestDistance });
      }
      this.cursor.replaceChildren();
      if (!found.length) { this.tip.hidden = true; return; }
      const nearest = found.reduce((a, b) => (b.distance < a.distance ? b : a));
      const header = alongX ? nearest.x : nearest.y;
      const mark = alongX ? this.xScale(header) : this.yScale(header);
      svgElement('line', alongX
        ? { x1: mark, x2: mark, y1: plot.top, y2: plot.bottom, class: 'chart-crosshair' }
        : { x1: plot.left, x2: plot.right, y1: mark, y2: mark, class: 'chart-crosshair' }, this.cursor);
      this.tip.replaceChildren();
      const independentLabel = alongX ? this.spec.x_label : this.spec.y_label;
      const dependentLabel = alongX ? this.spec.y_label : this.spec.x_label;
      htmlElement('div', 'tip-head', this.tip, `${independentLabel} = ${format(header)}`);
      for (const item of found) {
        const sx = this.xScale(item.x), sy = this.yScale(item.y);
        if (sx < plot.left - 1 || sx > plot.right + 1 || sy < plot.top - 1 || sy > plot.bottom + 1) continue;
        svgElement('circle', { cx: sx, cy: sy, r: 4.5, fill: item.series.colour, stroke: '#fff', 'stroke-width': 1.5 }, this.cursor);
        const row = htmlElement('div', 'tip-row', this.tip);
        row.style.setProperty('--swatch', item.series.colour);
        const value = alongX ? item.y : item.x;
        const here = alongX ? item.x : item.y;
        let content = `${item.series.label || dependentLabel}: ${format(value)}`;
        if (Math.abs(here - header) > 1e-9 * (Math.abs(header) + 1)) content += ` (at ${format(here)})`;
        if (item.series.hollow && item.series.hollow[item.index]) content += ', light cut off';
        row.textContent = content;
      }
      this.tip.hidden = false;
      const box = this.frame.getBoundingClientRect();
      const tipWidth = this.tip.offsetWidth, tipHeight = this.tip.offsetHeight;
      const left = px + 14 + tipWidth > box.width ? px - 14 - tipWidth : px + 14;
      const top = Math.max(0, Math.min(py - tipHeight / 2, box.height - tipHeight));
      this.tip.style.left = Math.max(0, left) + 'px';
      this.tip.style.top = top + 'px';
    }
  }

  // Draws the charts of a part of the page; ``late_panel.js`` calls it for what comes later.
  globalThis.raycrafterDrawCharts = root => root.querySelectorAll('.chart').forEach(container => {
    const data = container.querySelector('script[type="application/json"]');
    if (!data) return;
    const spec = JSON.parse(data.textContent);
    // Kept for the page's "Data" button (keys.js), which downloads every curve.
    const card = container.closest('.card');
    (globalThis.raycrafterCharts = globalThis.raycrafterCharts || []).push({
      plot: card && card.querySelector('h2') ? card.querySelector('h2').textContent : '', spec });
    new Chart(container, spec);
  });
  globalThis.raycrafterDrawCharts(document);
})();
