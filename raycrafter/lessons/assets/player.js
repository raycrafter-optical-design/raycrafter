// The lesson player (see raycrafter/lessons/pages.py and server.py): shows one step at a
// time, asks RayCrafter to put each step's design on its bench, and switches to RayCrafter.
(function () {
  const steps = Array.from(document.querySelectorAll("article.step"));
  const intro = document.querySelector("article.introduction");
  const status = document.getElementById("player-status");
  let current = 1;

  function element(id) { return document.getElementById(id); }

  function post(address) {
    return fetch(address, { method: "POST" }).then(function (answer) {
      if (!answer.ok) throw new Error(answer.status);
    });
  }

  function onTheBench() {
    status.textContent = "Step " + current + " is on the bench in RayCrafter";
  }

  // action: "step" loads the step's design; "open" leaves a step already loaded as it is.
  function show(number, action) {
    current = Math.max(1, Math.min(steps.length, number));
    steps.forEach(function (step, index) { step.hidden = index + 1 !== current; });
    intro.hidden = current !== 1;
    element("step-count").textContent = "Step " + current + " of " + steps.length;
    element("previous").disabled = current === 1;
    element("next").disabled = element("next-below").disabled = current === steps.length;
    window.scrollTo(0, 0);
    status.textContent = "Loading step " + current + " in RayCrafter…";
    post(action + "/" + current).then(onTheBench).catch(gone);
  }

  function gone() {
    status.textContent = "RayCrafter did not answer: is it still open? " +
      "If so, choose Help ▸ Optics tutorials again.";
  }

  // Held open by RayCrafter, so that it knows this page is here ("Switch to lesson").
  function listen() {
    fetch("listen").then(function (answer) {
      if (!answer.ok) throw new Error(answer.status);
      listen();
    }).catch(gone);
  }

  element("previous").addEventListener("click", function () { show(current - 1, "step"); });
  element("next").addEventListener("click", function () { show(current + 1, "step"); });
  element("next-below").addEventListener("click", function () { show(current + 1, "step"); });
  element("reset").addEventListener("click", function () { show(current, "step"); });
  element("switch").addEventListener("click", function () {
    post("show-app/" + current).then(onTheBench).catch(gone);
  });
  element("end").addEventListener("click", function () {
    post("../end").then(function () {
      status.textContent = "Lesson ended: your own design is back on the bench";
    }).catch(gone);
  });

  fetch("progress").then(function (answer) { return answer.json(); })
    .then(function (progress) { show(progress.step || 1, "open"); })
    .catch(function () { show(1, "open"); });
  listen();
})();
