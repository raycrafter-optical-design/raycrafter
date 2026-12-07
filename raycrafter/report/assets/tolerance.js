// The tolerance report's own behaviour (stage 6 of the redesign): the holder table sorts by the
// column clicked, and an error clicked in the ranked bars is found in the holder table.
'use strict';
(function () {
  // ---- sorting ----------------------------------------------------------------------------
  // A header says how its column sorts: data-sort="number" (by each cell's data-value, the
  // largest first), "order" (the order the rows came in, by the row's data-value), else text.
  document.querySelectorAll('table.sortable').forEach(table => {
    const body = table.tBodies[0];
    table.querySelectorAll('thead th').forEach((head, column) => {
      head.tabIndex = 0;
      head.setAttribute('role', 'button');
      const sort = () => {
        const kind = head.dataset.sort || 'text';
        const descending = head.getAttribute('aria-sort') === 'descending' || (kind === 'number' && !head.hasAttribute('aria-sort'));
        const key = row => {
          const cell = row.cells[column];
          if (kind === 'order') return Number(row.dataset.value);
          if (kind === 'number') return Number(cell.dataset.value ?? -1);
          return cell.textContent.trim().toLowerCase();
        };
        const rows = [...body.rows].sort((a, b) => {
          const x = key(a), y = key(b);
          return (x < y ? -1 : x > y ? 1 : 0) * (descending ? -1 : 1);
        });
        table.querySelectorAll('thead th').forEach(other => other.removeAttribute('aria-sort'));
        head.setAttribute('aria-sort', descending ? 'descending' : 'ascending');
        rows.forEach(row => body.appendChild(row));
      };
      head.addEventListener('click', sort);
      head.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); sort(); }
      });
    });
  });

  // ---- bars to table ----------------------------------------------------------------------
  function find(rank) {
    const selector = 'td[data-element="' + rank.dataset.element + '"][data-error="' + rank.dataset.error + '"]';
    return document.querySelector('.holder-table ' + selector);
  }
  function mark(rank, on) {
    const cell = find(rank);
    if (cell) cell.classList.toggle('linked-cell', on);
    rank.classList.toggle('hot', on);
  }
  document.querySelectorAll('li.rank').forEach(rank => {
    rank.addEventListener('mouseenter', () => mark(rank, true));
    rank.addEventListener('mouseleave', () => mark(rank, false));
    const pick = () => {
      const cell = find(rank);
      if (!cell) return;
      const part = cell.closest('.part');
      if (part && part.classList.contains('folded')) part.querySelector('.part-toggle').click();
      cell.scrollIntoView({ block: 'center', behavior: 'smooth' });
      cell.classList.add('picked-cell');
      setTimeout(() => cell.classList.remove('picked-cell'), 2200);
    };
    rank.addEventListener('click', pick);
    rank.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); pick(); }
    });
  });
})();
