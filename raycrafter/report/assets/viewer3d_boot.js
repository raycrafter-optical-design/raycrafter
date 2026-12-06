// Starts the 3D view of the RayCrafter HTML report (see raycrafter/report/viewer_3d.py). The page
// carries three.js, the viewer and the scene gzip-compressed in base64 (<script data-packed=...>);
// this unpacks them and runs the viewer. A classic script, not a module, so the page can say
// plainly when the browser is too old for it.
(async () => {
  const message = document.getElementById('viewer3d-message');
  const say = text => { if (message) message.textContent = text; };
  try {
    if (typeof DecompressionStream === 'undefined') {
      say('The 3D view needs a newer browser (Chrome 80, Firefox 113 or Safari 16.4, or later).');
      return;
    }
    const unpack = async name => {
      const packed = document.querySelector(`script[data-packed="${name}"]`).textContent.trim();
      const bytes = Uint8Array.from(atob(packed), character => character.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Response(stream).text();
    };
    const moduleUrl = text => URL.createObjectURL(new Blob([text], { type: 'text/javascript' }));

    // The modules import each other by name; give each name the address of its unpacked text.
    const urls = { three: moduleUrl(await unpack('three')) };
    const named = text => text.replace(/from '(three|three-orbit-controls)'/g, (_, name) => `from '${urls[name]}'`);
    urls['three-orbit-controls'] = moduleUrl(named(await unpack('three-orbit-controls')));
    globalThis.raycrafterScene = JSON.parse(await unpack('scene'));
    await import(moduleUrl(named(await unpack('viewer'))));
  } catch (error) {
    say('The 3D view could not start in this browser: ' + error.message);
  }
})();
