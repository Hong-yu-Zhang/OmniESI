'use strict';

(() => {
  const screen = $('#screen');
  const large = $('#screen video');
  let origin;
  let reduceMotion = reduced.matches;
  let visibleOnPage = !document.hidden;
  const reels = $$('.stage').map(stage => {
    const video = stage.querySelector('video');
    const button = stage.querySelector('.play-reel');
    const name = stage.closest('figure').querySelector('h3').textContent;
    const reel = {stage, video, button, name, inView: false, playing: !reduced.matches};
    const state = () => {
      button.setAttribute('aria-label', (video.paused ? 'Play ' : 'Pause ') + name);
      button.querySelector('use').setAttribute('href', video.paused ? '#play' : '#pause');
    };
    video.onplay = video.onpause = state;
    video.muted = true;
    button.onclick = () => {
      syncPreference();
      reel.playing = video.paused;
      update(reel);
    };
    stage.querySelector('.expand').onclick = () => {
      origin = reel;
      $('#reel-name').textContent = name;
      large.src = video.dataset.src;
      large.poster = video.poster;
      large.currentTime = video.currentTime;
      screen.showModal();
      refresh();
      if (reel.playing) large.play().catch(() => {});
    };
    state();
    return reel;
  });
  function update(reel) {
    const video = reel.video;
    if (reel.playing && reel.inView && visibleOnPage && !screen.open && !$('#viewer').open) {
      if (!video.hasAttribute('src')) video.src = video.dataset.src;
      if (video.paused) video.play().catch(() => {});
    } else video.pause();
  }
  function refresh() { reels.forEach(update); }
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const reel = reels.find(item => item.stage === entry.target);
      reel.inView = entry.isIntersecting;
      update(reel);
    }
  });
  reels.forEach(reel => observer.observe(reel.stage));
  function syncPreference() {
    if (reduceMotion === reduced.matches) return;
    reduceMotion = reduced.matches;
    for (const reel of reels) reel.playing = !reduceMotion;
    refresh();
  }
  reduced.addEventListener('change', syncPreference);
  document.addEventListener('visibilitychange', () => {
    visibleOnPage = !document.hidden;
    refresh();
  });
  screen.querySelector('button').onclick = () => screen.close();
  screen.addEventListener('click', e => { if (e.target === screen) screen.close(); });
  // Restore the inline playhead as soon as the dialog leaves the top layer.
  new MutationObserver(() => {
    if (screen.open) return;
    if (origin && large.readyState) {
      if (!origin.video.hasAttribute('src')) origin.video.src = origin.video.dataset.src;
      origin.video.currentTime = large.currentTime;
    }
    large.pause();
    large.removeAttribute('src');
    large.load();
    syncPreference();
    refresh();
  }).observe(screen, {attributeFilter: ['open']});
  new MutationObserver(refresh).observe($('#viewer'), {attributeFilter: ['open']});
  $('#watch-cases').addEventListener('click', () => playFilm(48));

  const scores = $('#scores');
  function reveal(hash) {
    const target = hash && document.getElementById(hash.slice(1));
    if (target && scores.contains(target)) scores.open = true;
  }
  for (const a of $$('.headlines a')) a.addEventListener('click', () => reveal(a.hash));
  window.addEventListener('hashchange', () => reveal(location.hash));
  reveal(location.hash);
})();
