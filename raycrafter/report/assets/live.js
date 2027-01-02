// Keeps the report served by RayCrafter up to date (see raycrafter/report/live_server.py): it
// waits to hear that there is a newer report, then reloads the page. A page in a hidden tab is
// reloaded when it is next looked at.
(() => {
  const RETRY_MS = 3000;
  const shown = Number(document.currentScript.dataset.revision); // what this page shows
  const saveButton = document.getElementById('save-button');
  if (saveButton) saveButton.addEventListener('click', () => {
    // A saved copy has every part, so the server waits for one that is not worked out yet
    if (document.querySelector('.late-panel')) {
      saveButton.textContent = 'Saves when ready…';
      document.addEventListener('raycrafter-panel-ready', () => { saveButton.textContent = 'Save'; }, { once: true });
    }
    location.href = 'download';
  });
  let latest = shown;

  function reloadIfOutOfDate() {
    if (latest !== shown && !document.hidden) location.reload();
  }

  async function watch() {
    for (;;) {
      try {
        // Answered when the report is no longer at this revision, or after a while.
        const response = await fetch('revision?after=' + latest);
        if (!response.ok) throw new Error(response.statusText);
        latest = Number(await response.text());
        reloadIfOutOfDate();
      } catch (error) {
        await new Promise(resolve => setTimeout(resolve, RETRY_MS));
      }
    }
  }

  document.addEventListener('visibilitychange', reloadIfOutOfDate);
  watch();
})();
