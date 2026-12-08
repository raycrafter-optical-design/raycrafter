// The "?" notes of the RayCrafter HTML report (see raycrafter/report/html_report.py).
const note = document.getElementById('explain');
const explanations = JSON.parse(document.getElementById('explanation-data').textContent);
const GAP = 8;                       // space between the "?" and the note
let activeButton = null;

// Place the note just below the "?" that opened it, its right edge under the icon's, so it appears
// where the reader is looking (it may cover the plot beneath). Only if it does not fit between the
// icon and the bottom of the window does it go above the icon, and if it fits neither way it stays
// below with a scrollbar of its own, so it is never off the screen.
function placeNote() {
  if (!activeButton) return;
  const buttonBox = activeButton.getBoundingClientRect();
  const margin = 8;
  note.style.maxHeight = '';
  const noteWidth = note.offsetWidth, noteHeight = note.offsetHeight;
  const roomBelow = window.innerHeight - buttonBox.bottom - GAP - margin;
  const roomAbove = buttonBox.top - GAP - margin;

  let top;                                            // viewport coordinates
  if (noteHeight <= roomBelow) {
    top = buttonBox.bottom + GAP;
  } else if (noteHeight <= roomAbove) {
    top = buttonBox.top - GAP - noteHeight;
  } else {
    top = buttonBox.bottom + GAP;
    note.style.maxHeight = Math.max(roomBelow, 120) + 'px';
  }
  const left = Math.max(margin, Math.min(buttonBox.right - noteWidth,
    window.innerWidth - noteWidth - margin));
  note.style.left = (left + window.scrollX) + 'px';
  note.style.top = (top + window.scrollY) + 'px';
}

function closeNote() {
  note.hidden = true;
  document.querySelectorAll('.card.active').forEach(card => card.classList.remove('active'));
  activeButton = null;
}

// Clicking a "?" shows its note; clicking the same one again hides it. The page is never dimmed or blocked.
document.querySelectorAll('.help').forEach(button => {
  button.addEventListener('click', () => {
    if (activeButton === button) { closeNote(); return; }
    closeNote();
    const entry = explanations[button.dataset.key];
    note.querySelector('h3').textContent = entry.title;
    note.querySelector('.body').innerHTML = entry.paragraphs.map(text => '<p>' + text + '</p>').join('');
    activeButton = button;
    button.closest('.card').classList.add('active');
    note.hidden = false;
    placeNote();
  });
});

note.querySelector('.close').addEventListener('click', closeNote);
document.addEventListener('keydown', event => { if (event.key === 'Escape') closeNote(); });
window.addEventListener('resize', placeNote);

// A section's heading folds it. Which are folded is kept for this tab, so that the live report,
// which reloads itself, keeps them.
const FOLDED_KEY = 'raycrafter-folded:' + location.pathname;
const folded = new Set(JSON.parse(sessionStorage.getItem(FOLDED_KEY) || '[]'));
document.querySelectorAll('.part').forEach(part => {
  const toggle = part.querySelector('.part-toggle');
  const show = open => {
    part.classList.toggle('folded', !open);
    toggle.setAttribute('aria-expanded', String(open));
  };
  show(!folded.has(part.dataset.part));
  toggle.addEventListener('click', () => {
    const open = part.classList.contains('folded');
    show(open);
    if (open) folded.delete(part.dataset.part); else folded.add(part.dataset.part);
    sessionStorage.setItem(FOLDED_KEY, JSON.stringify([...folded]));
    closeNote();
  });
});

// The Seidel card shows the sums; its button shows every surface's coefficients too. The choice
// is kept for this tab, so that the live report, which reloads itself, keeps it.
const SEIDEL_KEY = 'raycrafter-seidel-full:' + location.pathname;
document.querySelectorAll('.seidel').forEach(card => {
  const button = card.querySelector('.seidel-toggle');
  const sums = card.querySelector('.seidel-sums');
  const full = card.querySelector('.seidel-full');
  const show = expanded => {
    full.hidden = !expanded;
    sums.hidden = expanded;
    card.dataset.expanded = String(expanded);
    button.setAttribute('aria-expanded', String(expanded));
    button.textContent = expanded ? 'Sum only' : 'Full report';
  };
  let stored = null;
  try { stored = sessionStorage.getItem(SEIDEL_KEY); } catch (error) { /* no storage */ }
  show(stored === 'true');
  button.addEventListener('click', () => {
    const expanded = full.hidden;
    show(expanded);
    try { sessionStorage.setItem(SEIDEL_KEY, String(expanded)); } catch (error) { /* no storage */ }
  });
});

// The whole Seidel card, chart and table, the sums and the full report, is in mm (Zemax's S) or
// in waves (W040 to W311), never both.
const SEIDEL_UNITS_KEY = 'raycrafter-seidel-units:' + location.pathname;
document.querySelectorAll('.seidel-units').forEach(group => {
  const views = [...group.closest('.seidel').querySelectorAll('.seidel-view')];
  const buttons = [...group.querySelectorAll('button')];
  const show = units => {
    views.forEach(view => { view.hidden = view.dataset.units !== units; });
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.units === units)));
  };
  let stored = null;
  try { stored = sessionStorage.getItem(SEIDEL_UNITS_KEY); } catch (error) { /* no storage */ }
  show(stored === 'waves' ? 'waves' : 'mm');
  buttons.forEach(button => button.addEventListener('click', () => {
    show(button.dataset.units);
    try { sessionStorage.setItem(SEIDEL_UNITS_KEY, button.dataset.units); } catch (error) { /* no storage */ }
  }));
});

// The bar of section names marks the section being read.
const sectionLinks = [...document.querySelectorAll('nav.sections .links a')];
if (sectionLinks.length && 'IntersectionObserver' in window) {
  const visible = new Map();
  const mark = () => {
    const first = [...document.querySelectorAll('.part')].find(part => visible.get(part));
    sectionLinks.forEach(link => link.classList.toggle('current', Boolean(first) && link.hash === '#' + first.id));
  };
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => visible.set(entry.target, entry.isIntersecting));
    mark();
  }, { rootMargin: '-60px 0px -55% 0px' });
  document.querySelectorAll('.part').forEach(part => observer.observe(part));
}
// Following a link (in the bar, an indicator, a note) to a section that is folded, or to a card in
// one, opens it.
document.addEventListener('click', event => {
  const link = event.target.closest && event.target.closest('a[href^="#"]');
  if (!link || link.hash.length < 2) return;
  const target = document.getElementById(decodeURIComponent(link.hash.slice(1)));
  const part = target && target.closest('.part');
  if (part && part.classList.contains('folded')) part.querySelector('.part-toggle').click();
});

// Print or save as PDF: every section open, the 3D view as the picture it shows now.
const printButton = document.getElementById('print-button');
if (printButton) printButton.addEventListener('click', () => window.print());
let printedPicture = null;
window.addEventListener('beforeprint', () => {
  const canvas = document.querySelector('#viewer3d canvas');
  if (canvas && !printedPicture) {
    try {
      printedPicture = new Image();
      printedPicture.src = canvas.toDataURL('image/png');
      printedPicture.className = 'print-picture';
      canvas.after(printedPicture);
    } catch (error) { printedPicture = null; }
  }
});
window.addEventListener('afterprint', () => {
  if (printedPicture) printedPicture.remove();
  printedPicture = null;
});
