// The card "Simulated 2-photon images" (see raycrafter/report/two_photon_images_report.py): a click
// on a picture shows it large (enlarged.js), and the maps of the brightness are read out under the pointer.
(() => {
  const say = (tip, head, lines) => {
    tip.replaceChildren();
    for (const [index, text] of [head, ...lines].entries()) {
      const line = document.createElement('div');
      if (index === 0) line.className = 'tip-head';
      line.textContent = text;
      tip.appendChild(line);
    }
    tip.hidden = false;
  };

  function readOut(holder, map) {
    const drawing = holder.querySelector('svg'), tip = holder.querySelector('.chart-tip');
    const [left, top, width, height] = map.place;
    drawing.addEventListener('pointerleave', () => { tip.hidden = true; });
    drawing.addEventListener('pointermove', event => {
      const box = drawing.getBoundingClientRect();
      const px = event.clientX - box.left, py = event.clientY - box.top;
      const across = (px / box.width - left) / width, up = 1 - (py / box.height - top) / height;
      if (across < 0 || across > 1 || up < 0 || up > 1) { tip.hidden = true; return; }
      const at = (range, share) => (range[0] + share * (range[1] - range[0])).toFixed(1) + '°';
      const last = map.count - 1;
      const cell = Math.round(up * last) * map.count + Math.round(across * last);
      const brightness = map.brightness[cell], strehl = map.strehl[cell];
      const lines = brightness === null ? ['No spot here'] : [
        `${Math.round(brightness)} % of the brightest scan point`,
        brightness > 0.5 ? `${(1 / Math.sqrt(brightness / 100)).toFixed(2)} times the laser power makes up for it` : 'No light',
        `Strehl ratio ${strehl.toFixed(2)}`,
      ];
      say(tip, `${map.names[0]}=${at(map.across, across)}, ${map.names[1]}=${at(map.up, up)}`, lines);
      const beside = px + 14 + tip.offsetWidth > box.width ? px - 14 - tip.offsetWidth : px + 14;
      tip.style.left = Math.max(0, beside) + 'px';
      tip.style.top = Math.max(0, Math.min(py - tip.offsetHeight - 10, box.height - tip.offsetHeight)) + 'px';
    });
  }

  // For a part of the page; late_panel.js calls it for what comes later.
  globalThis.raycrafterDrawImages = root => {
    const buttons = [...root.querySelectorAll('.scan-picture:not(.waiting)')];
    const items = buttons.map(button => ({ title: button.dataset.title, plot: button.querySelector('svg') }));
    buttons.forEach((button, index) => button.addEventListener('click', () => {
      button.focus();  // Safari gives a clicked button no focus
      globalThis.raycrafterEnlarge(items, index, { others: 'other samples', closesOnPlot: true });
    }));
    root.querySelectorAll('.brightness-map:not(.waiting)').forEach(holder => {
      readOut(holder, JSON.parse(holder.querySelector('script').textContent));
    });
  };
  globalThis.raycrafterDrawImages(document);
})();
