// Entry point: memuat konfigurasi lalu menginisialisasi aplikasi. Modul lain ada di public/js/.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    playerNameDisplay, startBtn, startError, researchSessionInput,
  } = CA.dom;
  const S = CA.state;

  // ---- Start screen: load the locked player name + puzzle list ----
  //
  // The player name is fixed for this server instance (passed as a CLI
  // argument when the server was started) and is only ever displayed here,
  // never editable -- there's no input to type a different name into.

  async function loadConfig() {
    const res = await fetch('/api/config');
    const config = await res.json();
    S.playerName = config.playerName;
    S.researchSessionId = config.researchSessionId || '';
    S.researchStudyEnded = Boolean(config.researchStudyEnded);
    S.researchSetOpen = Boolean(config.researchSetOpen);
    S.setSessionId = config.setSessionId || '';
    S.setSessionStatus = config.setSessionStatus || 'idle';
    S.pendingRatingAttemptId = config.pendingReviewAttemptId || null;
    researchSessionInput.value = S.researchSessionId;
    CA.updateResearchControls();
    S.activePuzzleSet = config.puzzleSet || '';
    playerNameDisplay.textContent = S.playerName;
    S.reviewMode = Boolean(config.reviewMode);
    if (config.setConfig && config.setConfig.timeLimitMinutes) {
      S.timeLimitMinutes = Number(config.setConfig.timeLimitMinutes);
    }
    if (config.setConfig && config.setConfig.showTimerUI !== undefined) {
      S.showTimerUI = CA.isTimerUIVisible(config.setConfig.showTimerUI);
    } else {
      S.showTimerUI = true;
    }
    CA.applyTimerUIVisibility();

    S.startTimeMs = S.setSessionStatus === 'ended' ? null : config.sessionStartedAtMs || null;
  }

  // ---- Init ----

  async function init() {
    try {
      await loadConfig();
      await CA.loadPuzzleSets();
    } catch (e) {
      startError.textContent = e.message || 'Gagal memuat konfigurasi aplikasi.';
      startBtn.disabled = true;
      return;
    }

    let saved = CA.loadSavedState();
    if (S.setSessionStatus === 'ended') {
      CA.clearSavedState();
      CA.showSessionMessage('Set telah diakhiri. Silakan pilih set berikutnya.');
      if (S.reviewMode && S.pendingRatingAttemptId) CA.showRatingDialog(S.pendingRatingAttemptId);
      return;
    }
    if (saved && saved.setSessionId !== S.setSessionId) {
      CA.clearSavedState();
      saved = null;
    }
    S.setEndUncertain = Boolean(saved?.pendingManualEnd);
    if ((S.researchSetOpen || S.setSessionStatus === 'active') && (!saved || saved.setCompleted || saved.sessionExpired)) {
      S.pendingSetEndOutcome = saved?.sessionExpired ? 'timed_out' : saved?.setCompleted ? 'completed' : 'interrupted';
      startError.textContent = 'Penanda akhir set belum tersimpan. Coba lagi sebelum memulai set berikutnya.';
    }
    CA.updateResearchControls();

    // If the server has no active session (e.g. server was restarted, or
    // the previous session's time limit already expired and was auto-reset
    // by loadConfig), any saved state in sessionStorage is stale -- the
    // server can't grade or continue anything from that session, so trying
    // to resume it would leave the UI stuck on a dead screen. Discard it
    // and let the player start fresh from the start screen.
    if (saved && !S.startTimeMs) {
      CA.clearSavedState();
      return; // start screen is already visible by default
    }

    if (saved && saved.puzzleSet === S.activePuzzleSet && S.startTimeMs) {
      try {
        await CA.loadPuzzleList();
      } catch (e) {
        CA.clearSavedState();
        return;
      }
      const savedPuzzleStillExists = S.puzzleList.some((p) => p.id === saved.puzzleId);
      if (savedPuzzleStillExists) {
        CA.resumeAttempt(saved);
        CA.updateResearchControls();
        if (S.setEndUncertain) CA.showSessionMessage('Penutupan set belum dapat dipastikan. Klik Coba akhiri set untuk memeriksa ulang.', true);
      } else {
        // Stale state (e.g. the puzzle set changed since the last visit) --
        // don't try to resume something that no longer exists.
        CA.clearSavedState();
      }
    } else if (saved) {
      // A state from another set, or a state whose server session no longer
      // exists, must never resurrect old progress on the home screen.
      CA.clearSavedState();
    }
  }

  init();
})();
