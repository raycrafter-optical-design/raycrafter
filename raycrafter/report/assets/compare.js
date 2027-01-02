// The comparison page (see raycrafter/report/comparison.py). A click on a plot shows it large
// (enlarged.js); the left and right arrow keys step to the same plot of the other designs.
// A click on a row's title folds the row away, and again opens it.
// The designs' names stay in view below the bar of section names (--bar-height).
(function () {
  const bar = document.querySelector("nav.sections");
  function keepNamesBelowBar() {
    if (bar) document.documentElement.style.setProperty("--bar-height", bar.offsetHeight + "px");
  }
  keepNamesBelowBar();
  window.addEventListener("resize", keepNamesBelowBar);

  function plotsInRow(cell) {
    // A row's plots may lie side by side or one under the other
    return Array.from(cell.closest("tbody").querySelectorAll("td.plot"));
  }

  function show(cell) {
    const cells = plotsInRow(cell);
    const items = cells.map(function (each) {
      return { title: each.dataset.plot + " — " + each.dataset.design, plot: each.querySelector("svg") };
    });
    globalThis.raycrafterEnlarge(items, cells.indexOf(cell), { others: "other designs" });
  }

  document.querySelectorAll("td.plot").forEach(function (cell) {
    cell.addEventListener("click", function () { show(cell); });
  });
  document.querySelectorAll(".row-toggle").forEach(function (button) {
    button.addEventListener("click", function () {
      const folded = button.closest("tbody").classList.toggle("folded");
      button.setAttribute("aria-expanded", String(!folded));
    });
  });
})();
