// The maps over a scan in the RayCrafter HTML report (see raycrafter/report/scan_map_report.py). Each
// <div class="scan-map"> holds its data as JSON: the angles, a list of "views" (the Strehl ratio, the RMS
// wavefront), each with every cell's text and colours, and what a hover says of each cell (its
// "lines"). This draws a view as an SVG grid, and the read-out as the curves have it (charts.js).
// The values are the page's data, not part of a picture, so a switch can draw another view in place.
(() => {
  const SVG = 'http://www.w3.org/2000/svg';
  const WIDTH = 480, HEIGHT = 350, LEFT = 58, TOP = 4, RIGHT = 6, BOTTOM = 42;  // of a view's drawing
  const CORNER = 0.12;  // of a cell's sides, missing where part of the light is cut off
  const INSET = 0.07;   // of a cell, from its edge to the frame of a diffraction-limited one

  function svgElement(name, attributes, parent, text) {
    const element = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes || {})) element.setAttribute(key, value);
    if (text !== undefined) element.textContent = text;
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

  class ScanMap {
    constructor(container, spec) {
      this.spec = spec;
      container.replaceChildren();
      const row = htmlElement('div', 'scan-map-views', container);
      for (const view of spec.views) {
        const holder = htmlElement('figure', 'scan-map-view', row);
        htmlElement('figcaption', '', holder, view.label);
        this.draw(holder, view);
      }
    }

    // One view: a cell for each pair of angles, the lowest angles at the bottom left.
    draw(holder, view) {
      const { across, up, cells } = this.spec;
      const svg = svgElement('svg', { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: 'img', 'aria-label': view.label }, holder);
      const tip = htmlElement('div', 'chart-tip', holder);
      tip.hidden = true;
      const w = (WIDTH - LEFT - RIGHT) / across.length, h = (HEIGHT - TOP - BOTTOM) / up.length;
      const ticks = svgElement('g', { class: 'chart-text' }, svg);
      across.forEach((angle, column) => svgElement('text',
        { x: LEFT + (column + 0.5) * w, y: HEIGHT - BOTTOM + 15, 'text-anchor': 'middle' }, ticks, angle));
      up.forEach((angle, row) => svgElement('text',
        { x: LEFT - 7, y: HEIGHT - BOTTOM - (row + 0.5) * h + 4, 'text-anchor': 'end' }, ticks, angle));
      svgElement('text', { class: 'chart-label', x: LEFT + (WIDTH - LEFT - RIGHT) / 2, y: HEIGHT - 6,
        'text-anchor': 'middle' }, svg, this.spec.x_label);
      svgElement('text', { class: 'chart-label', 'text-anchor': 'middle',
        transform: `translate(13 ${TOP + (HEIGHT - TOP - BOTTOM) / 2}) rotate(-90)` }, svg, this.spec.y_label);
      view.cells.forEach((cell, number) => {
        const column = number % across.length, row = Math.floor(number / across.length);
        const x = LEFT + column * w, y = HEIGHT - BOTTOM - (row + 1) * h;
        const group = svgElement('g', { class: 'scan-cell', 'data-cell': number }, svg);
        const cut = cells[number].cut ? CORNER : 0;
        svgElement('path', { class: cell.colour ? 'scan-cell-face' : 'scan-cell-face scan-cell-bare',
          fill: cell.colour || 'transparent',
          d: `M${x},${y}h${w * (1 - cut)}l${w * cut},${h * cut}v${h * (1 - cut)}h${-w}z` }, group);
        if (cell.framed) {
          svgElement('rect', { x: x + INSET * w, y: y + INSET * h, width: w * (1 - 2 * INSET),
            height: h * (1 - 2 * INSET), fill: 'none', stroke: cell.ink, 'stroke-width': 2 }, group);
        }
        const text = svgElement('text', { class: 'scan-cell-text', x: x + w / 2, y: y + h / 2,
          'text-anchor': 'middle', 'dominant-baseline': 'central' }, group, cell.text);
        text.setAttribute('fill', cell.ink || 'var(--text)');
        group.addEventListener('pointermove', event => this.say(holder, tip, cells[number], event));
        group.addEventListener('pointerleave', () => { tip.hidden = true; });
      });
    }

    say(holder, tip, cell, event) {
      tip.replaceChildren();
      htmlElement('div', 'tip-head', tip, cell.head);
      for (const line of cell.lines) htmlElement('div', '', tip, line);
      tip.hidden = false;
      const box = holder.getBoundingClientRect();
      const px = event.clientX - box.left, py = event.clientY - box.top;
      const left = px + 14 + tip.offsetWidth > box.width ? px - 14 - tip.offsetWidth : px + 14;
      tip.style.left = Math.max(0, left) + 'px';
      tip.style.top = Math.max(0, Math.min(py - tip.offsetHeight / 2, box.height - tip.offsetHeight)) + 'px';
    }
  }

  document.querySelectorAll('.scan-map').forEach(container => {
    const data = container.querySelector('script[type="application/json"]');
    if (data) new ScanMap(container, JSON.parse(data.textContent));
  });
})();
