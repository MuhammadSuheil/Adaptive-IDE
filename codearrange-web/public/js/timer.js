// Timer sesi set dan penanganan batas waktu.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    timerLabel, finishBtn, tryAgainBtn, nextPuzzleBtn, feedback,
  } = CA.dom;
  const S = CA.state;

  function applyTimerUIVisibility() {
    if (!S.showTimerUI) {
      timerLabel.classList.add('hidden');
    } else {
      timerLabel.classList.remove('hidden');
    }
  }

  // ---- Timer ----

  function startTimer() {
    stopTimer();
    updateTimerLabel();
    S.timerIntervalId = setInterval(updateTimerLabel, 200);
  }

  function stopTimer() {
    if (S.timerIntervalId !== null) {
      clearInterval(S.timerIntervalId);
      S.timerIntervalId = null;
    }
  }

  function updateTimerLabel() {
    if (S.setEndInProgress || S.setEndUncertain) return;
    applyTimerUIVisibility();
    if (!S.startTimeMs) {
      timerLabel.textContent = '0:00';
      return;
    }
    if (S.setCompleted) {
      const displayElapsed = S.finishedElapsedMs || (S.startTimeMs ? Date.now() - S.startTimeMs : 0);
      const label = CA.formatElapsed(displayElapsed);
      timerLabel.textContent = S.timeLimitMinutes ? `${label} / ${S.timeLimitMinutes}:00` : label;
      timerLabel.classList.remove('timeout');
      return;
    }
    const elapsedMs = Math.max(0, Date.now() - S.startTimeMs);
    let label = CA.formatElapsed(elapsedMs);

    if (S.timeLimitMinutes) {
      const limitMs = S.timeLimitMinutes * 60 * 1000;
      const displayElapsed = S.sessionExpired || elapsedMs >= limitMs ? limitMs : elapsedMs;
      label = `${CA.formatElapsed(displayElapsed)} / ${S.timeLimitMinutes}:00`;

      if (elapsedMs >= limitMs) {
        if (!S.sessionExpired) {
          S.sessionExpired = true;
          handleSessionTimeout();
        }
      }
    }

    timerLabel.textContent = label;
    if (S.sessionExpired) {
      timerLabel.classList.add('timeout');
    } else {
      timerLabel.classList.remove('timeout');
    }
  }

  async function handleSessionTimeout() {
    if (S.setCompleted || S.setSessionStatus === 'ended' || S.setEndInProgress || S.setEndUncertain || S.puzzleLoading || S.submissionInProgress) return;
    S.sessionExpired = true;
    stopTimer();
    finishBtn.disabled = true;
    tryAgainBtn.disabled = true;
    nextPuzzleBtn.textContent = 'Kembali ke Menu Awal';
    nextPuzzleBtn.disabled = false;

    if (!S.finished && S.currentPuzzleId) {
      await CA.submitAttempt('timeout');
    } else {
      await CA.endResearchSet('timed_out');
      const msg = 'Batas waktu telah tercapai. Sesi ujian telah berakhir.';
      if (!feedback.textContent) {
        feedback.textContent = msg;
        feedback.className = 'feedback error';
      } else if (!feedback.textContent.includes('Sesi ujian telah berakhir')) {
        feedback.textContent += ' Sesi ujian telah berakhir.';
      }
      CA.saveState();
    }
  }

  Object.assign(CA, {
    applyTimerUIVisibility, startTimer, stopTimer, updateTimerLabel, handleSessionTimeout,
  });
})();
