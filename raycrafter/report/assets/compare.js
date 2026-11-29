// The comparison page's enlarged view (see raycrafter/report/comparison.py): a click on a
// plot shows it large; the left and right arrow keys step to the same plot of the other
// designs; Escape, or a click outside the plot, closes it.
(function () {
  const overlay = document.getElementById("enlarged");
  const title = overlay.querySelector(".enlarged-title");
  const holder = overlay.querySelector(".enlarged-plot");
  let shown = null; // the cell whose plot is enlarged

  function plotsInRow(cell) {
    return Array.from(cell.parentElement.querySelectorAll("td.plot"));
  }

  function show(cell) {
    shown = cell;
    title.textContent = cell.dataset.plot + " — " + cell.dataset.design;
    holder.replaceChildren(cell.querySelector("svg").cloneNode(true));
    const others = plotsInRow(cell).length > 1;
    overlay.querySelector(".enlarged-hint").hidden = !others;
    overlay.hidden = false;
  }

  function step(by) {
    const cells = plotsInRow(shown);
    const next = (cells.indexOf(shown) + by + cells.length) % cells.length;
    show(cells[next]);
  }

  document.querySelectorAll("td.plot").forEach(function (cell) {
    cell.addEventListener("click", function () { show(cell); });
  });
  overlay.addEventListener("click", function (event) {
    if (!holder.contains(event.target)) overlay.hidden = true;
  });
  document.addEventListener("keydown", function (event) {
    if (overlay.hidden) return;
    if (event.key === "Escape") overlay.hidden = true;
    else if (event.key === "ArrowRight") step(1);
    else if (event.key === "ArrowLeft") step(-1);
    else return;
    event.preventDefault();
  });
})();
