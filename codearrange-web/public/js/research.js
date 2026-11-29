// Kontrol sesi penelitian: penanda event, akhiri set, akhiri studi.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    startBtn, startError, retryResearchEndBtn, researchSessionInput, researchSessionLinkBtn,
    researchSessionStatus, endStudyStartBtn, endStudyPuzzleBtn, setSessionFeedback, puzzleScreen,
    finishBtn, tryAgainBtn, prevPuzzleBtn, nextPuzzleBtn,
  } = CA.dom;
  const S = CA.state;

  function showSessionMessage(message, isError = false) {
    const target = puzzleScreen.classList.contains('hidden') ? startError : setSessionFeedback;
    target.textContent = message;
    target.className = `feedback ${isError ? 'error' : 'success'}${message ? '' : ' hidden'}`;
  }

  function updateResearchControls() {
    const linked = Boolean(S.researchSessionId);
    researchSessionStatus.textContent = linked
      ? `Terhubung ke sesi ${S.researchSessionId}${S.researchStudyEnded ? ' (sudah diakhiri)' : ''}.`
      : '';
    researchSessionStatus.className = linked ? 'feedback success' : 'feedback';
    endStudyStartBtn.disabled = !linked || S.researchStudyEnded || S.researchSetOpen
      || S.setSessionStatus === 'active' || S.studyEndInProgress || S.startInProgress || Boolean(S.pendingRatingAttemptId);
    endStudyPuzzleBtn.disabled = S.setSessionStatus !== 'active' || !S.currentPuzzleData
      || S.puzzleLoading || S.submissionInProgress || S.setEndInProgress || S.startInProgress
      || Boolean(S.pendingRatingAttemptId) || S.ratingSaveInProgress || S.sessionExpired || S.setCompleted;
    endStudyPuzzleBtn.textContent = S.setEndUncertain ? 'Coba akhiri set' : 'Akhiri set';
    startBtn.disabled = S.availablePuzzleSets.length === 0 || S.researchStudyEnded
      || Boolean(S.pendingSetEndOutcome) || S.researchSetOpen || S.setSessionStatus === 'active' || S.startInProgress
      || Boolean(S.pendingRatingAttemptId);
    retryResearchEndBtn.classList.toggle('hidden', !S.pendingSetEndOutcome);
    retryResearchEndBtn.disabled = S.setEndInProgress;
    if (S.setEndInProgress || S.setEndUncertain) {
      for (const button of [finishBtn, tryAgainBtn, prevPuzzleBtn, nextPuzzleBtn]) button.disabled = true;
    }
  }

  async function requestSetEnd(outcome, targetId = S.setSessionId) {
    const response = await fetch('/api/session/end-set', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ setSessionId: targetId, outcome, puzzleId: S.currentPuzzleId || undefined }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Set gagal diakhiri.');
    if (data.setSessionId !== targetId || data.setSessionStatus !== 'ended') {
      throw new Error('Status penutupan set tidak dapat dipastikan.');
    }
    return data;
  }

  async function endActiveSet() {
    if (endStudyPuzzleBtn.disabled || S.setEndInProgress) return;
    if (!S.setEndUncertain && !window.confirm('Akhiri set ini? Jawaban yang belum disubmit tidak akan dinilai. Anda dapat memilih set lain setelahnya.')) return;
    const targetId = S.setSessionId;
    S.setEndInProgress = true;
    updateResearchControls();
    CA.saveState();
    showSessionMessage('Mengakhiri set...');
    let closed = false;
    try {
      await requestSetEnd('stopped_manually', targetId);
      closed = true;
    } catch (error) {
      // A lost response may follow a successful append. Reconcile before retrying.
      let state;
      try {
        const response = await fetch('/api/config');
        if (response.ok) state = await response.json();
      } catch (ignored) {}
      closed = state?.setSessionId === targetId && state.setSessionStatus === 'ended';
      if (!closed) {
        S.setEndUncertain = !state || state.setSessionId !== targetId;
        showSessionMessage(`${error.message} ${S.setEndUncertain
          ? 'Status belum dapat dipastikan. Klik Coba akhiri set untuk memeriksa ulang.'
          : 'Set masih aktif. Anda dapat melanjutkan atau mencoba Akhiri set lagi.'}`, true);
      }
    } finally {
      S.setEndInProgress = false;
      if (closed) {
        S.setSessionStatus = 'ended';
        S.researchSetOpen = false;
        S.pendingSetEndOutcome = '';
        S.setEndUncertain = false;
        await CA.goToStartScreen('Set telah diakhiri. Silakan pilih set berikutnya.');
      } else {
        if (!S.setEndUncertain) {
          finishBtn.disabled = S.finished || S.sessionExpired || S.setCompleted;
          tryAgainBtn.disabled = S.sessionExpired || S.setCompleted;
          CA.updatePrevPuzzleButtonState();
          CA.updateNextPuzzleButtonState();
          CA.updateNextPuzzleButtonLabel();
          CA.updateTimerLabel();
        }
        CA.saveState();
      }
      updateResearchControls();
    }
  }

  async function endResearchSet(outcome) {
    if (S.setSessionStatus === 'ended') return true;
    S.setEndInProgress = true;
    updateResearchControls();
    try {
      await requestSetEnd(outcome);
      S.setSessionStatus = 'ended';
      S.researchSetOpen = false;
      S.pendingSetEndOutcome = '';
      return true;
    } catch (error) {
      S.pendingSetEndOutcome = outcome;
      showSessionMessage(`Penanda akhir set gagal disimpan: ${error.message}. Coba simpan akhir set dari menu awal.`, true);
      return false;
    } finally {
      S.setEndInProgress = false;
      updateResearchControls();
    }
  }

  retryResearchEndBtn.addEventListener('click', () => endResearchSet(S.pendingSetEndOutcome));

  async function recordResearchEvent(eventType, details = {}) {
    if (!S.researchSessionId) return false;
    const res = await fetch('/api/research/events', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ eventType, setSessionId: S.setSessionId, ...details }),
    });
    let data = {};
    try { data = await res.json(); } catch (e) {}
    if (!res.ok) throw new Error(data.error || 'Event penelitian gagal disimpan.');
    if (eventType === 'study_ended') {
      S.researchStudyEnded = true;
    }
    if (eventType === 'set_started') S.researchSetOpen = true;
    if (eventType === 'set_ended' || eventType === 'study_ended') S.researchSetOpen = false;
    updateResearchControls();
    return true;
  }

  researchSessionLinkBtn.addEventListener('click', async () => {
    researchSessionStatus.textContent = 'Memvalidasi folder sesi sensor…';
    researchSessionStatus.className = 'feedback';
    researchSessionLinkBtn.disabled = true;
    try {
      const res = await fetch('/api/research/session/link', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: researchSessionInput.value.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Sesi sensor tidak dapat dihubungkan.');
      S.researchSessionId = data.sessionId;
      S.researchStudyEnded = false;
      updateResearchControls();
    } catch (error) {
      researchSessionStatus.textContent = error.message;
      researchSessionStatus.className = 'feedback error';
    } finally {
      researchSessionLinkBtn.disabled = false;
    }
  });

  async function endResearchStudy() {
    if (!S.researchSessionId || S.researchStudyEnded || S.studyEndInProgress) return;
    if (!window.confirm('Akhiri penandaan sesi penelitian ini? Perekaman sensor tetap berjalan sampai dihentikan terpisah.')) return;
    S.studyEndInProgress = true;
    updateResearchControls();
    try {
      await recordResearchEvent('study_ended');
      showSessionMessage('Sesi penelitian telah diakhiri. Perekaman sensor tetap berjalan sampai dihentikan terpisah.');
    } catch (error) {
      showSessionMessage(error.message, true);
    } finally {
      S.studyEndInProgress = false;
      updateResearchControls();
    }
  }
  endStudyStartBtn.addEventListener('click', endResearchStudy);
  endStudyPuzzleBtn.addEventListener('click', endActiveSet);

  Object.assign(CA, {
    showSessionMessage, updateResearchControls, endResearchSet, recordResearchEvent,
  });
})();
