// Daftar set/soal, navigasi Prev/Next/Try Again, mulai set, kembali ke menu awal.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    startScreen, setSelect, startBtn, startError, setSessionFeedback, puzzleScreen,
    activePlayerLabel, tryAgainBtn, prevPuzzleBtn, nextPuzzleBtn, ratingModal,
  } = CA.dom;
  const S = CA.state;

  async function loadPuzzleList() {
    const res = await fetch('/api/puzzles');
    if (!res.ok) throw new Error('Gagal memuat daftar soal.');
    S.puzzleList = await res.json();
    return S.puzzleList;
  }

  async function loadPuzzleSets() {
    const res = await fetch('/api/puzzle-sets');
    if (!res.ok) throw new Error('Gagal memuat daftar set soal.');
    S.availablePuzzleSets = await res.json();
    setSelect.innerHTML = '';
    for (const set of S.availablePuzzleSets) {
      const option = document.createElement('option');
      option.value = set.key;
      option.textContent = set.label;
      setSelect.appendChild(option);
    }
    if (S.activePuzzleSet && S.availablePuzzleSets.some((set) => set.key === S.activePuzzleSet)) {
      setSelect.value = S.activePuzzleSet;
    }
    CA.updateResearchControls();
    if (S.availablePuzzleSets.length === 0) {
      startError.textContent = 'Tidak ada set soal yang tersedia.';
    }
  }

  // "Next puzzle" and "Prev puzzle" walk puzzleList in the same flat order
  // used to build the dropdown (server's filename sort), ignoring the type
  // groupings -- so they still have a well-defined neighbour even across a
  // type boundary.
  function hasNextPuzzle() {
    const index = S.puzzleList.findIndex((p) => p.id === S.currentPuzzleId);
    return index !== -1 && index < S.puzzleList.length - 1;
  }

  function getNextPuzzle() {
    const index = S.puzzleList.findIndex((p) => p.id === S.currentPuzzleId);
    return index === -1 ? null : S.puzzleList[index + 1] || null;
  }

  function hasPrevPuzzle() {
    const index = S.puzzleList.findIndex((p) => p.id === S.currentPuzzleId);
    return index > 0;
  }

  function getPrevPuzzle() {
    const index = S.puzzleList.findIndex((p) => p.id === S.currentPuzzleId);
    return index > 0 ? S.puzzleList[index - 1] : null;
  }

  // The label reflects what clicking the button will actually do. Both this
  // and the click handler call hasNextPuzzle()/getNextPuzzle() fresh rather
  // than caching a decision, so they can't drift out of sync with each
  // other -- nothing changes puzzleList or currentPuzzleId between an
  // attempt starting and the button being clicked, so recomputing is cheap
  // and keeps there being exactly one source of truth.
  function updateNextPuzzleButtonLabel() {
    if (S.sessionExpired || S.setCompleted || !hasNextPuzzle()) {
      nextPuzzleBtn.textContent = 'Kembali ke Menu Awal';
    } else {
      nextPuzzleBtn.textContent = 'Soal Berikutnya';
    }
  }

  function updateNextPuzzleButtonState() {
    if (S.sessionExpired || S.setCompleted) {
      nextPuzzleBtn.disabled = false;
      return;
    }
    if (hasNextPuzzle()) {
      // Peserta dapat langsung beralih ke soal berikutnya kapan saja (melewati/skip soal)
      nextPuzzleBtn.disabled = false;
    } else {
      // Di soal terakhir: HANYA aktif jika seluruh soal dalam set/folder telah selesai dengan benar
      nextPuzzleBtn.disabled = !CA.areAllPuzzlesCompleted();
    }
  }

  // Tombol Soal Sebelumnya aktif jika ada soal sebelumnya dan sesi belum selesai/timeout
  function updatePrevPuzzleButtonState() {
    if (S.sessionExpired || S.setCompleted) {
      prevPuzzleBtn.disabled = true;
      return;
    }
    prevPuzzleBtn.disabled = !hasPrevPuzzle();
  }

  async function selectPuzzleSet(setKey) {
    const res = await fetch('/api/session/select-set', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ puzzleSet: setKey }),
    });
    let data = {};
    try {
      data = await res.json();
    } catch (e) {}
    if (!res.ok) throw new Error(data.error || 'Set soal tidak dapat dipilih.');

    S.activePuzzleSet = data.puzzleSet;
    S.setSessionId = data.setSessionId;
    S.setSessionStatus = data.setSessionStatus;
    S.setEndUncertain = false;
    const config = data.setConfig || {};
    S.timeLimitMinutes = config.timeLimitMinutes ? Number(config.timeLimitMinutes) : null;
    S.showTimerUI = config.showTimerUI === undefined ? true : CA.isTimerUIVisible(config.showTimerUI);
    CA.applyTimerUIVisibility();
    return data;
  }

  startBtn.addEventListener('click', async () => {
    if (S.startInProgress || startBtn.disabled) return;
    if (!setSelect.value) {
      startError.textContent = 'Tidak ada set soal yang tersedia untuk dimulai.';
      return;
    }
    startError.textContent = '';
    startError.className = 'feedback error';
    S.startInProgress = true;
    CA.updateResearchControls();
    try {
      await startSelectedSet();
    } finally {
      S.startInProgress = false;
      CA.updateResearchControls();
    }
  });

  async function startSelectedSet() {
    try {
      await selectPuzzleSet(setSelect.value);
    } catch (e) {
      startError.textContent = e.message || 'Set soal tidak dapat dimuat.';
      return;
    }

    // Selecting a set always discards the previous set's browser state,
    // including when loading the new puzzle list subsequently fails.
    CA.clearSavedState();
    CA.stopTimer();
    S.startTimeMs = null;
    S.sessionExpired = false;
    S.setCompleted = false;
    S.currentPuzzleId = null;
    S.currentPuzzleData = null;
    S.puzzleSessionCache.clear();

    try {
      await loadPuzzleList();
    } catch (e) {
      startError.textContent = e.message || 'Gagal memuat soal dari set tersebut.';
      return;
    }
    if (S.puzzleList.length === 0) {
      startError.textContent = 'Tidak ada soal ditemukan pada set soal ini.';
      return;
    }

    // Starting from the home screen always creates a fresh set session.
    startScreen.classList.add('hidden');
    puzzleScreen.classList.remove('hidden');
    activePlayerLabel.textContent = `Peserta: ${S.playerName}`;

    await CA.beginAttempt(S.puzzleList[0].id);
  }

  // Allow pressing Enter in the set picker to start.
  setSelect.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') startBtn.click();
  });

  tryAgainBtn.addEventListener('click', () => {
    if (S.puzzleLoading || S.submissionInProgress || S.setEndInProgress || S.setEndUncertain) return;
    if (!S.currentPuzzleId || S.sessionExpired || S.setCompleted) return;
    if (S.timeLimitMinutes && S.startTimeMs && Date.now() - S.startTimeMs >= S.timeLimitMinutes * 60 * 1000) {
      CA.handleSessionTimeout();
      return;
    }
    S.puzzleSessionCache.delete(S.currentPuzzleId);
    CA.beginAttempt(S.currentPuzzleId, true);
  });

  prevPuzzleBtn.addEventListener('click', () => {
    if (S.puzzleLoading || S.submissionInProgress || S.setEndInProgress || S.setEndUncertain) return;
    if (prevPuzzleBtn.disabled) return;
    if (S.sessionExpired || S.setCompleted) return;

    if (S.timeLimitMinutes && S.startTimeMs && Date.now() - S.startTimeMs >= S.timeLimitMinutes * 60 * 1000) {
      CA.handleSessionTimeout();
      return;
    }

    const prev = getPrevPuzzle();
    if (prev) {
      CA.saveCurrentPuzzleToCache();
      CA.saveState();
      CA.beginAttempt(prev.id);
    }
  });

  nextPuzzleBtn.addEventListener('click', () => {
    if (S.puzzleLoading || S.submissionInProgress || S.setEndInProgress || S.setEndUncertain) return;
    if (nextPuzzleBtn.disabled) return;

    if (S.sessionExpired || S.setCompleted || (!hasNextPuzzle() && CA.areAllPuzzlesCompleted())) {
      goToStartScreen();
      return;
    }

    if (S.timeLimitMinutes && S.startTimeMs && Date.now() - S.startTimeMs >= S.timeLimitMinutes * 60 * 1000) {
      CA.handleSessionTimeout();
      return;
    }

    const next = getNextPuzzle();
    if (next) {
      CA.saveCurrentPuzzleToCache();
      CA.saveState();
      CA.beginAttempt(next.id);
    } else {
      if (S.sessionExpired || S.setCompleted || CA.areAllPuzzlesCompleted()) {
        goToStartScreen();
      }
    }
  });

  async function goToStartScreen(message = '') {
    CA.stopTimer();
    S.finished = false;
    S.sessionExpired = false;
    S.setCompleted = false;
    S.isDragging = false;
    S.startTimeMs = null;
    S.currentPuzzleId = null;
    S.currentPuzzleData = null;
    S.pendingRatingAttemptId = null;
    S.pausedAtMs = null;
    S.puzzleSessionCache.clear();
    ratingModal.classList.add('hidden');
    CA.clearFeedback();
    puzzleScreen.classList.add('hidden');
    startScreen.classList.remove('hidden');
    setSessionFeedback.textContent = '';
    setSessionFeedback.classList.add('hidden');
    if (!S.pendingSetEndOutcome) {
      startError.textContent = message;
      startError.className = `feedback ${message ? 'success' : 'error'}`;
    } else {
      startError.textContent = 'Penanda akhir set belum tersimpan. Klik Coba simpan akhir set sebelum memilih set berikutnya.';
      startError.className = 'feedback error';
    }
    CA.clearSavedState(); // leaving the puzzle screen deliberately means "start fresh" next time
    CA.updateResearchControls();
  }

  Object.assign(CA, {
    loadPuzzleList, loadPuzzleSets, hasNextPuzzle, hasPrevPuzzle, updateNextPuzzleButtonLabel,
    updateNextPuzzleButtonState, updatePrevPuzzleButtonState, goToStartScreen,
  });
})();
