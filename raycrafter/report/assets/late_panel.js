// Fills in a part of the live report that takes long to work out (see raycrafter/report/late_panel.py):
// asks RayCrafter for it, again and again, until it is there. Only pages that RayCrafter serves have this.
(() => {
  const RETRY_MS = 3000;
  const panel = document.querySelector('.late-panel');
  if (!panel) return;

  async function fill() {
    for (;;) {
      try {
        // Answered when it is ready, or after a while with "not yet" (204)
        const response = await fetch('panel?key=' + panel.dataset.key);
        if (response.status === 200) {
          panel.innerHTML = await response.text();
          panel.classList.remove('late-panel');
          globalThis.raycrafterDrawCharts(panel);
          globalThis.raycrafterDrawImages(panel);
          document.dispatchEvent(new Event('raycrafter-panel-ready'));
          return;
        }
        if (response.status !== 204) throw new Error(response.statusText);  // of a design that has changed
      } catch (error) {
        await new Promise(resolve => setTimeout(resolve, RETRY_MS));
      }
    }
  }
  fill();
})();
