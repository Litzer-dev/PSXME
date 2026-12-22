const paths = {
  gallery:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  save:'M4 3h13l4 4v14H3V3z M8 3v6h8V3 M8 21v-7h8v7',
  download:'M12 3v12m-5-5 5 5 5-5 M4 15v5h16v-5',
  upload:'M12 16V4m-5 5 5-5 5 5 M4 15v5h16v-5',
  camera:'M3 6h4l2-3h6l2 3h4v14H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  person:'M16 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M4 21v-2a5 5 0 0 1 5-5h6a5 5 0 0 1 5 5v2',
  portrait:'M3 8V3h5m8 0h5v5m0 8v5h-5M8 21H3v-5 M9 9v2m6-2v2m-6 4q3 3 6 0',
  tune:'M3 6h4m4 0h10M3 12h10m4 0h4M3 18h5m4 0h9 M7 4h4v4H7z M13 10h4v4h-4z M8 16h4v4H8z',
  expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  layers:'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
  motion:'M3 4h18v16H3z M8 4v16 M16 4v16 M3 9h5m8 0h5M3 15h5m8 0h5',
  close:'M5 5l14 14M5 19 19 5',
};

function landscape(era) {
  const [sky, glow, mountain, ridge, sun] = {
    classic:['#51488f','#f39fca','#7957ae','#392e68','#ffe0a7'],
    hero:['#174769','#81dacb','#357992','#183854','#fff8cc'],
    crisp:['#a04d64','#ffb076','#cd6959','#612e4a','#ffe3ab'],
  }[era];
  const city = era === 'hero' ? '<path fill="#224858" d="M4 31V20h5v-6h3V7h1v7h3v11h3v-5h5v11zm42 0V18h5v-7h2v7h4v13z"/>' : '';
  return `<svg viewBox="0 0 64 64" preserveAspectRatio="none" aria-hidden="true" shape-rendering="crispEdges">
    <defs><linearGradient id="${era}Sky" x2="0" y2="1"><stop stop-color="${sky}"/><stop offset=".45" stop-color="${glow}"/><stop offset="1" stop-color="${mountain}"/></linearGradient>
    <linearGradient id="${era}Shade" x2="0" y2="1"><stop offset=".3" stop-color="#101120" stop-opacity="0"/><stop offset="1" stop-color="#101120" stop-opacity=".96"/></linearGradient></defs>
    <path fill="url(#${era}Sky)" d="M0 0h64v64H0z"/>
    <circle fill="${sun}" cx="${era==='crisp'?23:40}" cy="19" r="9"/>
    <path fill="#ffffff55" d="M5 10h9v1H5zm6-2h10v1H11zm30 7h14v1H41zM8 5h1v1H8zm45 1h1v1h-1z"/>
    <path fill="${mountain}" d="M0 19l8 6 10-10 14 12 6-4 9 6 17-14v28H0z"/>
    ${city}
    <path fill="${ridge}" d="M0 22l12 5 7 6 14-4 7 2 14-8 10-2v14H0z"/>
    <path fill="${sun}" opacity=".55" d="M24 36h15v1H24zm6 3h12v1H30zm-5 3h9v1h-9z"/>
    <path fill="${ridge}" d="M0 33l14 5 8 6 18 1 15-10 9-3v32H0z"/>
    <path fill="url(#${era}Shade)" d="M0 0h64v64H0z"/></svg>`;
}

export function refreshRanges() {
  for (const slider of document.querySelectorAll('input[type=range]')) {
    const fraction = (slider.valueAsNumber - Number(slider.min)) / (Number(slider.max) - Number(slider.min));
    slider.style.setProperty('--fill', fraction * 100 + '%');
  }
}

export function setupStudio() {
  const byId = id => document.getElementById(id);
  for (const el of document.querySelectorAll('[data-icon]')) {
    el.insertAdjacentHTML('afterbegin', `<svg aria-hidden="true" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[el.dataset.icon]}"/></svg>`);
  }
  for (const button of document.querySelectorAll('[data-era]')) {
    button.insertAdjacentHTML('afterbegin', landscape(button.dataset.era));
  }
  for (const zone of document.querySelectorAll('.dropzone')) {
    zone.addEventListener('keydown', e => {
      if (['Enter', ' '].includes(e.key)) {
        e.preventDefault();
        zone.querySelector('input').click();
      }
    });
  }
  for (const attribute of ['tool','panel']) {
    const buttons = document.querySelectorAll('[data-' + attribute + ']');
    for (const button of buttons) button.addEventListener('click', () => {
      for (const peer of buttons) {
        peer.setAttribute('aria-pressed', String(peer === button));
        if (attribute === 'tool') byId(peer.dataset.tool).hidden = peer !== button;
      }
      if (attribute === 'panel') document.body.classList.toggle('appearance', button.dataset.panel === 'right');
    });
  }
  const dialog = byId('exportDialog');
  byId('openExport').onclick = () => {
    byId('exportStatus').textContent = '';
    dialog.showModal();
  };
  byId('closeExport').onclick = () => dialog.close();
  dialog.addEventListener('click', e => {
    if (e.target === dialog && !dialog.matches(':hover')) dialog.close();
  });
  const focus = byId('focusView');
  focus.onclick = () => {
    const active = document.body.classList.toggle('focus');
    focus.setAttribute('aria-pressed', String(active));
    focus.title = active ? 'Exit focus view' : 'Focus view';
  };
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !dialog.open && byId('galleryModal').hidden && byId('boothModal').hidden &&
        document.body.classList.contains('focus') && byId('hudPlayBanner').hidden) focus.click();
  });
  document.addEventListener('input', refreshRanges);
  refreshRanges();
}
