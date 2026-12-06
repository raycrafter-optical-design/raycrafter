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
