// What ties the design report's plots together (stage 5 of the redesign; the data are written by
// raycrafter/report/report_linked.py and the drawings are tagged by raycrafter/report/linking.py).
// - the row of fields: click hides or shows a field in every plot and in the 3D view; resting on
//   one lightens the field's drawings and dims the others;
// - the parts: resting on a lens in the ray diagram names it, clicking it (or its row in the table
//   of parts) picks it in both.
'use strict';
(function () {
  const root = document.documentElement;

  // ---- fields -----------------------------------------------------------------------------
  const hidden = new Set();
  globalThis.raycrafterHiddenFields = hidden;
  const chips = [...document.querySelectorAll('.field-chip')];

  function drawingsOfField(index) {
    return document.querySelectorAll('.linked[data-field="' + index + '"]');
  }
  function applyFields() {
    document.querySelectorAll('.linked[data-field]').forEach(drawing => {
      drawing.classList.toggle('field-hidden', hidden.has(Number(drawing.dataset.field)));
    });
    chips.forEach(chip => chip.setAttribute('aria-pressed', String(!hidden.has(Number(chip.dataset.field)))));
    window.dispatchEvent(new Event('raycrafter:fields'));
  }
  function highlight(index) {
    document.querySelectorAll('.linked[data-field]').forEach(drawing => {
      const dim = index !== null && Number(drawing.dataset.field) !== index;
      drawing.classList.toggle('field-dim', dim);
    });
  }
  chips.forEach(chip => {
    const index = Number(chip.dataset.field);
    chip.addEventListener('click', () => {
      if (hidden.has(index)) hidden.delete(index); else hidden.add(index);
      applyFields();
    });
    chip.addEventListener('mouseenter', () => highlight(index));
    chip.addEventListener('mouseleave', () => highlight(null));
    chip.addEventListener('focus', () => highlight(index));
    chip.addEventListener('blur', () => highlight(null));
  });

  // ---- parts ------------------------------------------------------------------------------
  const tip = document.createElement('div');
  tip.id = 'part-tip';
  tip.hidden = true;
  document.body.appendChild(tip);
  const rowOf = index => document.querySelector('.part-row[data-element="' + index + '"]');
  const drawingsOfElement = index => document.querySelectorAll('.linked[data-element="' + index + '"]');
  let picked = null;

  function pick(index) {
    const same = picked === index;
    document.querySelectorAll('.part-row.picked, .linked.picked').forEach(each => each.classList.remove('picked'));
    picked = same ? null : index;
    if (picked === null) return;
    const row = rowOf(picked);
    if (row) { row.classList.add('picked'); row.scrollIntoView({ block: 'nearest' }); }
    drawingsOfElement(picked).forEach(drawing => drawing.classList.add('picked'));
  }
  function hot(index, on) {
    const row = rowOf(index);
    if (row) row.classList.toggle('hot', on);
    drawingsOfElement(index).forEach(drawing => drawing.classList.toggle('hot', on));
  }
  function showTip(event, index) {
    const row = rowOf(index);
    if (!row) return;
    tip.textContent = row.dataset.tip;
    tip.hidden = false;
    const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = (event.clientY + 16 + tip.offsetHeight > window.innerHeight
      ? event.clientY - tip.offsetHeight - 10 : event.clientY + 16) + 'px';
  }
  document.addEventListener('mouseover', event => {
    const target = event.target.closest && event.target.closest('.linked[data-element]');
    if (target) { hot(Number(target.dataset.element), true); showTip(event, Number(target.dataset.element)); }
  });
  document.addEventListener('mousemove', event => {
    const target = event.target.closest && event.target.closest('.linked[data-element]');
    if (target) showTip(event, Number(target.dataset.element)); else tip.hidden = true;
  });
  document.addEventListener('mouseout', event => {
    const target = event.target.closest && event.target.closest('.linked[data-element]');
    if (target) { hot(Number(target.dataset.element), false); tip.hidden = true; }
  });
  document.addEventListener('click', event => {
    const target = event.target.closest && event.target.closest('.linked[data-element], .part-row');
    if (target) pick(Number(target.dataset.element));
  });
  document.addEventListener('keydown', event => {
    const row = event.target.closest && event.target.closest('.part-row');
    if (row && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); pick(Number(row.dataset.element)); }
  });
  document.querySelectorAll('.part-row').forEach(row => {
    row.addEventListener('mouseenter', () => hot(Number(row.dataset.element), true));
    row.addEventListener('mouseleave', () => hot(Number(row.dataset.element), false));
  });
})();
