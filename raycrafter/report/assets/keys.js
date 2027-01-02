// Keys and extras of the report pages (stage 8 of the redesign): j and k step between sections,
// "/" opens a list of the page's cards to jump to, and the "Data" button downloads every plotted
// curve as one JSON file.
'use strict';
(function () {
  const typing = target => target && (target.isContentEditable
    || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName));

  // ---- j / k between sections -------------------------------------------------------------
  // The bar of names is as high as its rows (it wraps, and holds the fields or the grid of scan
  // points): report.css keeps that much clear above a section jumped to (scroll-margin-top).
  const bar = document.querySelector('nav.sections');
  const measureBar = () => {
    if (bar) document.documentElement.style.setProperty('--bar-height', bar.offsetHeight + 'px');
  };
  measureBar();
  if (bar) new ResizeObserver(measureBar).observe(bar);
  const anchor = () => (bar ? bar.offsetHeight : 82) + 14;  // where a section lands
  const parts = () => [...document.querySelectorAll('.part')];
  function stepSection(by) {
    const list = parts();
    if (!list.length) return;
    const tops = list.map(part => part.getBoundingClientRect().top);
    let current = -1;  // the section being read: the last one whose top has passed the bar
    tops.forEach((top, i) => { if (top <= anchor() + 24) current = i; });
    let target;
    if (by > 0) target = list[Math.min(current + 1, list.length - 1)];
    else if (current >= 0 && tops[current] < anchor() - 8) target = list[current];  // back to its start
    else target = list[Math.max(current - 1, 0)];
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // ---- "/" jump list ----------------------------------------------------------------------
  let box = null;
  function jumpBox() {
    if (box) return box;
    box = document.createElement('div');
    box.id = 'jump';
    box.hidden = true;
    box.setAttribute('role', 'dialog');
    box.setAttribute('aria-label', 'Jump to');
    box.innerHTML = '<input type="text" placeholder="Jump to a section or plot" aria-label="Jump to"><ul></ul>';
    document.body.appendChild(box);
    const input = box.querySelector('input');
    input.addEventListener('input', () => fill(input.value));
    input.addEventListener('keydown', event => {
      const items = [...box.querySelectorAll('li:not([hidden])')];
      const at = items.findIndex(item => item.classList.contains('on'));
      if (event.key === 'Escape') { closeJump(); }
      else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        const next = Math.max(0, Math.min(items.length - 1, at + (event.key === 'ArrowDown' ? 1 : -1)));
        items.forEach((item, i) => item.classList.toggle('on', i === next));
        items[next]?.scrollIntoView({ block: 'nearest' });
      } else if (event.key === 'Enter') {
        event.preventDefault();
        (items[Math.max(at, 0)])?.click();
      }
    });
    box.addEventListener('click', event => { if (event.target === box) closeJump(); });
    return box;
  }
  function targets() {
    const found = [];
    document.querySelectorAll('.part').forEach(part => {
      found.push({ name: part.querySelector('.part-name')?.textContent || part.id, element: part, kind: 'section' });
      part.querySelectorAll('.card[id]').forEach(card => {
        const heading = card.querySelector('h2');
        if (heading) found.push({ name: heading.textContent, element: card, kind: 'plot' });
      });
    });
    return found;
  }
  function fill(text) {
    const list = jumpBox().querySelector('ul');
    const words = text.toLowerCase().split(/\s+/).filter(Boolean);
    list.replaceChildren();
    for (const target of targets()) {
      if (!words.every(word => target.name.toLowerCase().includes(word))) continue;
      const item = document.createElement('li');
      item.textContent = target.name;
      item.dataset.kind = target.kind;
      item.addEventListener('click', () => {
        closeJump();
        const part = target.element.closest('.part');
        if (part && part.classList.contains('folded')) part.querySelector('.part-toggle').click();
        target.element.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      list.appendChild(item);
    }
    list.firstElementChild?.classList.add('on');
  }
  function openJump() {
    const dialog = jumpBox();
    dialog.hidden = false;
    const input = dialog.querySelector('input');
    input.value = '';
    fill('');
    input.focus();
  }
  function closeJump() { if (box) box.hidden = true; }

  document.addEventListener('keydown', event => {
    if (event.ctrlKey || event.metaKey || event.altKey || typing(event.target)) return;
    if (event.key === 'j') stepSection(1);
    else if (event.key === 'k') stepSection(-1);
    else if (event.key === '/') { event.preventDefault(); openJump(); }
  });

  // ---- download the plotted data ----------------------------------------------------------
  const button = document.getElementById('download-data');
  if (button) {
    const plotted = globalThis.raycrafterCharts || [];  // registered by charts.js
    if (!plotted.length) button.hidden = true;
    button.addEventListener('click', () => {
      const charts = plotted.map(({ plot, spec }) => ({
        plot, name: spec.name, x_label: spec.x_label, y_label: spec.y_label,
        series: spec.series.map(({ label, x, y }) => ({ label, x, y })),
        references: spec.references.map(({ label, value, vertical }) => ({ label, value, vertical })),
      }));
      const data = { page: document.title, charts };
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
      link.download = 'raycrafter-plotted-data.json';
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });
  }
})();
