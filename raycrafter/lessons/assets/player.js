// The lesson player (see raycrafter/lessons/pages.py and server.py): shows one step at a
// time, and asks RayCrafter to put each step's design on its bench.
(function () {
  const steps = Array.from(document.querySelectorAll("article.step"));
  const status = document.getElementById("player-status");
  let current = 1;

  function post(address) {
    return fetch(address, { method: "POST" }).then(function (answer) {
      if (!answer.ok) throw new Error(answer.status);
    });
  }

  function show(number, tellApp) {
    current = Math.max(1, Math.min(steps.length, number));
    steps.forEach(function (step, index) { step.hidden = index + 1 !== current; });
    document.getElementById("step-count").textContent = "Step " + current + " of " + steps.length;
    document.getElementById("previous").disabled = current === 1;
    document.getElementById("next").disabled = current === steps.length;
    window.scrollTo(0, 0);
    if (!tellApp) return;
    status.textContent = "Loading step " + current + " in RayCrafter…";
    post("step/" + current).then(function () {
      status.textContent = "Step " + current + " is on the bench in RayCrafter";
    }).catch(function () {
      status.textContent = "RayCrafter did not answer: is it still open?";
    });
  }

  document.getElementById("previous").addEventListener("click", function () { show(current - 1, true); });
  document.getElementById("next").addEventListener("click", function () { show(current + 1, true); });
  document.getElementById("reset").addEventListener("click", function () { show(current, true); });
  document.getElementById("end").addEventListener("click", function () {
    post("../end").then(function () {
      status.textContent = "Lesson ended: your own design is back on the bench";
    });
  });

  fetch("progress").then(function (answer) { return answer.json(); })
    .then(function (progress) { show(progress.step || 1, true); })
    .catch(function () { show(1, true); });
})();
