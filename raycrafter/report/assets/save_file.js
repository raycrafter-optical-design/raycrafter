// The Save button of a page opened from a file, such as the tolerance report (see
// with_file_save_button in raycrafter/report/page_server.py): it saves a copy of the page. A
// file:// page may not read its own file, so the copy is made from the document.
(() => {
  const script = document.currentScript;
  const fileName = script.dataset.name;
  const button = document.getElementById('save-button');
  if (!button) return;
  // A report still filling in reloads itself, and a copy of it would do so for ever. The banner
  // that names the parts not checked is on finished reports too.
  if (document.querySelector('.live-banner:not(.stopped):not(.not-checked)')) {
    button.remove();
    return;
  }
  // Taken now, before the scripts below have run and changed the page: it ends at this script.
  const top = '<!DOCTYPE html>\n' + document.documentElement.outerHTML;
  button.addEventListener('click', () => {
    let rest = '';
    for (let next = script.nextElementSibling; next; next = next.nextElementSibling) {
      if (next.tagName === 'SCRIPT') rest += next.outerHTML + '\n';
    }
    // In two parts, so that whoever looks for the end of the page's body does not find it here.
    const end = top.lastIndexOf('</' + 'body>');
    const copy = top.slice(0, end) + rest + top.slice(end);
    const address = URL.createObjectURL(new Blob([copy], { type: 'text/html' }));
    const link = document.createElement('a');
    link.href = address;
    link.download = fileName;
    link.click();
    setTimeout(() => URL.revokeObjectURL(address), 1000);
  });
})();
