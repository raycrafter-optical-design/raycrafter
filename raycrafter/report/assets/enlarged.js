// Shows a plot or a picture large over the page (the #enlarged of raycrafter/report/report_page.py), for
// the comparison page (compare.js) and the pictures of a scan (two_photon_images.js). The left and right
// arrow keys step through the others it was opened with. Escape, the button or a click beside the plot
// closes it, and the keyboard is then back where it was.
(() => {
  const overlay = document.getElementById('enlarged');
  const title = overlay.querySelector('.enlarged-title');
  const holder = overlay.querySelector('.enlarged-plot');
  const hint = overlay.querySelector('.enlarged-hint');
  const closeButton = overlay.querySelector('.enlarged-close');
  let items = [], shown = 0, closesOnPlot = false, before = null;

  function show(index) {
    shown = (index + items.length) % items.length;
    title.textContent = items[shown].title;
    holder.replaceChildren(items[shown].plot.cloneNode(true));
  }

  function close() {
    overlay.hidden = true;
    holder.replaceChildren();
    if (before) before.focus({ preventScroll: true });
  }

  // `items`: {title, plot} of each, `plot` being the element to show a copy of. `others`: what the arrows
  // step to, in words. `closesOnPlot`: a click on the plot itself closes it too.
  globalThis.raycrafterEnlarge = (list, index, options = {}) => {
    items = list;
    closesOnPlot = Boolean(options.closesOnPlot);
    before = document.activeElement;
    hint.textContent = (list.length > 1 ? `← → ${options.others} · ` : '') + 'Esc closes';
    show(index);
    overlay.hidden = false;
    closeButton.focus({ preventScroll: true });
  };

  closeButton.addEventListener('click', close);
  overlay.addEventListener('click', event => {
    if (event.target !== closeButton && (closesOnPlot || !holder.contains(event.target))) close();
  });
  document.addEventListener('keydown', event => {
    if (overlay.hidden) return;
    if (event.key === 'Escape') close();
    else if (event.key === 'ArrowRight') show(shown + 1);
    else if (event.key === 'ArrowLeft') show(shown - 1);
    else if (event.key === 'Tab') closeButton.focus();  // the only thing to go to
    else if (['Enter', ' '].includes(event.key)) return;  // for the button
    else { event.stopImmediatePropagation(); return; }  // no keys of the page under it (keys.js)
    event.preventDefault();
  });
})();
