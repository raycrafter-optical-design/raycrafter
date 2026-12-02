// RayMan diagrams in a lesson (see raycrafter/lessons/rayman.py): opens RayMan over the page,
// in a frame from its own web site, with the lesson's scene on its bench. The messages are
// those of RayMan's workbooks: it says "ready", is sent the scene, and sends back each change.
// Back in the lesson, the student's drawing takes the place of the starting picture.
(function () {
  const WAIT_MS = 10000; // after this long without "ready", say that RayMan cannot be reached

  function make(tag, className, text) {
    const made = document.createElement(tag);
    made.className = className;
    if (text) made.textContent = text;
    return made;
  }

  // The address of a page that is nothing but RayMan's drawing of a scene. It is a "data:"
  // address, and its frame is sandboxed without "allow-same-origin", so RayMan's script there
  // can learn nothing about the lesson's page (a "srcdoc" frame would be told its address).
  function drawingAddress(embedScript, scene) {
    const end = "</scr" + "ipt>";
    return "data:text/html;charset=utf-8," + encodeURIComponent(
      '<!doctype html><meta charset="utf-8">' +
      "<style>body{margin:0}.rayman{height:100vh}</style>" +
      '<script src="' + embedScript + '" defer>' + end +
      '<div class="rayman" data-enlarge="off" data-open="off">' +
      '<script type="application/json">' + scene.replace(/</g, "\\u003c") + end + "</div>");
  }

  function setUp(figure) {
    const address = figure.dataset.address;
    const rayManOrigin = new URL(address).origin;
    const openButton = figure.querySelector(".rayman-open");
    let scene = figure.querySelector('script[type="application/json"]').textContent;
    const view = figure.querySelector(".rayman-view");
    const start = scene;
    let overlay = null; // made when first opened, then hidden, so that the drawing is kept
    let drawing = null; // the frame that shows the student's drawing in the lesson
    let drawn = start; // the scene it shows

    function showDrawing() {
      if (scene === drawn) return;
      drawn = scene;
      const frame = document.createElement("iframe");
      frame.title = "Your drawing";
      frame.tabIndex = -1;
      frame.referrerPolicy = "no-referrer";
      frame.setAttribute("sandbox", "allow-scripts");
      frame.src = drawingAddress(figure.dataset.embed, scene);
      if (drawing === null) {
        // A frame takes the clicks on it, so a clear button over it opens RayMan.
        const cover = make("button", "rayman-cover");
        cover.title = "Carry on drawing in RayMan";
        cover.setAttribute("aria-label", cover.title);
        cover.addEventListener("click", open);
        view.replaceChildren(frame, cover);
      } else {
        drawing.replaceWith(frame);
      }
      drawing = frame;
    }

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
        openButton.textContent = "Carry on drawing in RayMan";
        showDrawing();
      });

      frame.src = address;
      bar.append(back, note);
      overlay.append(bar, status, frame);
      document.body.appendChild(overlay);
    }

    function open() {
      if (overlay === null) build();
      overlay.hidden = false;
      document.body.style.overflow = "hidden";
    }

    openButton.addEventListener("click", open);
    view.addEventListener("click", function () { if (drawing === null) open(); });
  }

  document.querySelectorAll("figure.rayman").forEach(setUp);
})();
