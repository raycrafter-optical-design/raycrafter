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

// The Tutorial switch shows the card of teaching overlays. Its setting is kept in the
// browser, so the live report, which reloads itself, keeps it.
const tutorialSwitch = document.getElementById('tutorial-switch');
if (tutorialSwitch) {
  const showTutorial = on => document.body.classList.toggle('tutorial-on', on);
  tutorialSwitch.checked = localStorage.getItem('raycrafter-tutorial') === 'on';
  showTutorial(tutorialSwitch.checked);
  tutorialSwitch.addEventListener('change', () => {
    localStorage.setItem('raycrafter-tutorial', tutorialSwitch.checked ? 'on' : 'off');
    showTutorial(tutorialSwitch.checked);
  });
}

// The theme button: automatic (the browser's setting), light, dark, in turn. The choice is kept in
// the browser (see THEME_SCRIPT in report_page.py, which applies it before the page is drawn).
const themeButton = document.getElementById('theme-toggle');
if (themeButton) {
  const THEMES = ['auto', 'light', 'dark'];
  const current = () => localStorage.getItem('raycrafter-theme') || 'auto';
  const label = () => { themeButton.textContent = 'Theme: ' + current(); };
  label();
  themeButton.addEventListener('click', () => {
    const next = THEMES[(THEMES.indexOf(current()) + 1) % THEMES.length];
    if (next === 'auto') localStorage.removeItem('raycrafter-theme');
    else localStorage.setItem('raycrafter-theme', next);
    if (next === 'auto') delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = next;
    label();
  });
}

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
// Following a link to a section that is folded opens it.
sectionLinks.forEach(link => link.addEventListener('click', () => {
  const part = document.querySelector(link.hash);
  if (part && part.classList.contains('folded')) part.querySelector('.part-toggle').click();
}));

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
