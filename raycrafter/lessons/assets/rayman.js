// RayMan diagrams in a lesson (see raycrafter/lessons/rayman.py): opens RayMan over the page,
// in a frame from its own web site, with the lesson's scene on its bench. The messages are
// those of RayMan's workbooks: it says "ready", is sent the scene, and sends back each change.
(function () {
  const WAIT_MS = 10000; // after this long without "ready", say that RayMan cannot be reached

  function make(tag, className, text) {
    const made = document.createElement(tag);
    made.className = className;
    if (text) made.textContent = text;
    return made;
  }

  function setUp(figure) {
    const address = figure.dataset.address;
    const rayManOrigin = new URL(address).origin;
    const openButton = figure.querySelector(".rayman-open");
    let scene = figure.querySelector('script[type="application/json"]').textContent;
    let overlay = null; // made when first opened, then hidden, so that the drawing is kept

    function build() {
      overlay = make("div", "rayman-over");
      const bar = make("div", "rayman-bar");
      const back = make("button", "primary", "← Back to the lesson");
      const note = make("span", "rayman-note", figure.querySelector("figcaption").textContent);
      const status = make("p", "rayman-status", "Opening RayMan…");
      const frame = document.createElement("iframe");
      let ready = false;
      frame.title = "RayMan";
      // No referrer: this page's address holds the token that drives RayCrafter.
      frame.referrerPolicy = "no-referrer";
      frame.setAttribute("sandbox",
        "allow-scripts allow-same-origin allow-modals allow-popups allow-downloads");

      window.addEventListener("message", function (event) {
        if (event.source !== frame.contentWindow || event.origin !== rayManOrigin) return;
        const message = event.data || {};
        if (message.rayman === "ready") {
          ready = true;
          status.hidden = true;
          frame.focus(); // so that RayMan's keys work at once
          frame.contentWindow.postMessage({ rayman: "open", id: "lesson", scene: scene },
            rayManOrigin);
        } else if (message.rayman === "scene" && typeof message.scene === "string") {
          scene = message.scene; // so that a frame that reloads gets the drawing back
        }
      });
      setTimeout(function () {
        if (!ready) status.textContent = "RayMan could not be reached. It needs a connection " +
          "to the internet; the starting diagram is shown in the lesson.";
      }, WAIT_MS);
      back.addEventListener("click", function () {
        overlay.hidden = true;
        document.body.style.overflow = "";
        openButton.textContent = "Back to your drawing in RayMan";
      });

      frame.src = address;
      bar.append(back, note);
      overlay.append(bar, status, frame);
      document.body.appendChild(overlay);
    }

    openButton.addEventListener("click", function () {
      if (overlay === null) build();
      overlay.hidden = false;
      document.body.style.overflow = "hidden";
    });
  }

  document.querySelectorAll("figure.rayman").forEach(setUp);
})();
