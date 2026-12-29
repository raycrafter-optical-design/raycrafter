// The Save button of a page that RayCrafter serves once (see raycrafter/report/page_server.py): it
// saves the page as one file that works without RayCrafter. The copy is fetched when the page
// opens, as the server ends when the next page is served or RayCrafter is closed.
(() => {
  const fileName = document.currentScript.dataset.name;
  const button = document.getElementById('save-button');
  if (!button) return;
  button.disabled = true;
  window.addEventListener('load', async () => {
    try {
      const response = await fetch('copy');
      if (!response.ok) throw new Error(response.statusText);
      const address = URL.createObjectURL(await response.blob());
      button.addEventListener('click', () => {
        const link = document.createElement('a');
        link.href = address;
        link.download = fileName;
        link.click();
      });
      button.disabled = false;
    } catch (error) {
      button.remove(); // the page was opened again after its server had ended
    }
  });
})();
