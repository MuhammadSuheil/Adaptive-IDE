// Siklus pengerjaan soal: memuat, melanjutkan, dan mengirim jawaban.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    startScreen, setSessionFeedback, puzzleScreen, activePlayerLabel, activePuzzleTypeLabel,
    timerLabel, descriptionContent, availableList, solutionList, finishBtn, tryAgainBtn,
    prevPuzzleBtn, nextPuzzleBtn, feedback, ratingModal,
  } = CA.dom;
  const S = CA.state;

  // ---- Puzzle loading / attempt lifecycle ----

  // Starts an attempt at puzzleId.
  // Fetches a fresh copy of the puzzle from the server.
  // The global session timer keeps running continuously across attempts.
  async function beginAttempt(puzzleId, forceFresh = false) {
    if (S.puzzleLoading || S.submissionInProgress || S.setEndInProgress || S.setEndUncertain || S.setSessionStatus === 'ended') return;
    S.puzzleLoading = true;
    CA.updateResearchControls();
    const requestedSessionId = S.setSessionId;
    try {
      await loadAttempt(puzzleId, forceFresh, requestedSessionId);
    } catch (error) {
      CA.showSessionMessage(`Gagal memuat soal: ${error.message}`, true);
    } finally {
      S.puzzleLoading = false;
      CA.updateResearchControls();
      if (S.sessionExpired && S.setSessionStatus === 'active') CA.handleSessionTimeout();
    }
  }

  async function loadAttempt(puzzleId, forceFresh, requestedSessionId) {
    setSessionFeedback.textContent = '';
    setSessionFeedback.classList.add('hidden');
    // Simpan susunan tile soal yang sedang aktif sebelum berpindah
    if (S.currentPuzzleId && S.currentPuzzleId !== puzzleId && S.currentPuzzleData) {
      CA.saveCurrentPuzzleToCache();
    }

    S.currentPuzzleId = puzzleId;
    ratingModal.classList.add('hidden');
    S.pendingRatingAttemptId = null;
    S.pausedAtMs = null;

    if (!forceFresh && S.puzzleSessionCache.has(puzzleId)) {
      const cached = S.puzzleSessionCache.get(puzzleId);
      S.currentPuzzleData = cached.puzzle;
      S.finished = Boolean(cached.finished);
      S.finishedElapsedMs = cached.finishedElapsedMs;
      S.finishedPerLine = cached.finishedPerLine;
      S.finishedExplanation = cached.finishedExplanation || null;
      S.pendingRatingAttemptId = cached.pendingRatingAttemptId || null;

      activePuzzleTypeLabel.textContent =
        cached.puzzle.type && cached.puzzle.type !== 'uncategorized' ? CA.humanizeType(cached.puzzle.type) : '';
      CA.applyMode(cached.puzzle.mode);
      CA.renderDescription(cached.puzzle.description);
      CA.renderTiles(cached.puzzle.lines, cached.availableOrder, cached.solutionOrder);

      if (S.researchSessionId) {
        try {
          await CA.recordResearchEvent('puzzle_started', { puzzleId, eventTimeMs: Date.now() });
        } catch (error) {
          feedback.textContent = `Penanda soal gagal disimpan: ${error.message}. Hubungi peneliti sebelum melanjutkan.`;
          feedback.className = 'feedback error';
          finishBtn.disabled = true;
          nextPuzzleBtn.disabled = true;
          return;
        }
      }

      CA.updatePrevPuzzleButtonState();
      CA.updateNextPuzzleButtonState();
      CA.updateNextPuzzleButtonLabel();

      if (S.finished) {
        finishBtn.disabled = true;
        tryAgainBtn.disabled = S.sessionExpired || S.setCompleted;
        CA.revealIndentation();
        for (const li of solutionList.children) {
          const id = Number(li.dataset.id);
          if (S.finishedPerLine && Object.prototype.hasOwnProperty.call(S.finishedPerLine, id)) {
            li.classList.add(S.finishedPerLine[id] ? 'correct' : 'incorrect');
          }
        }
        feedback.textContent = cached.feedbackText || '';
        feedback.className = cached.feedbackClass || 'feedback';
        CA.showExplanation(S.finishedExplanation);
      } else {
        finishBtn.disabled = S.sessionExpired;
        tryAgainBtn.disabled = S.sessionExpired;
        clearFeedback();
      }

      if (!S.startTimeMs) {
        S.startTimeMs = Date.now();
        S.sessionExpired = false;
      }
      CA.applyTimerUIVisibility();
      if (!S.sessionExpired && !S.setCompleted) {
        CA.startTimer();
      } else {
        CA.updateTimerLabel();
      }
      CA.saveState();
      return;
    }

    // Inisialisasi awal / fresh attempt dari server
    S.currentPuzzleData = null;
    S.finished = false;
    S.finishedElapsedMs = null;
    S.finishedPerLine = null;
    S.finishedExplanation = null;
    clearFeedback();

    const res = await fetch(`/api/puzzles/${encodeURIComponent(puzzleId)}?setSessionId=${encodeURIComponent(requestedSessionId)}`);
    if (!res.ok) {
      descriptionContent.innerHTML = '';
      descriptionContent.appendChild(CA.textParagraph('Gagal memuat soal tersebut.'));
      return;
    }
    const puzzle = await res.json();
    if (requestedSessionId !== S.setSessionId) return;
    if (puzzle.setSessionId !== requestedSessionId) throw new Error('Soal berasal dari sesi set yang berbeda.');
    S.setSessionStatus = puzzle.setSessionStatus;
    S.currentPuzzleData = puzzle;
    activePuzzleTypeLabel.textContent = puzzle.type && puzzle.type !== 'uncategorized' ? CA.humanizeType(puzzle.type) : '';
    CA.applyMode(puzzle.mode);
    CA.renderDescription(puzzle.description);
    CA.renderTiles(puzzle.lines, puzzle.lines.map((line) => line.id), []);

    if (S.researchSessionId) {
      try {
        if (!S.researchSetOpen) await CA.recordResearchEvent('set_started');
        await CA.recordResearchEvent('puzzle_started', { puzzleId, eventTimeMs: Date.now() });
      } catch (error) {
        feedback.textContent = `Penanda soal gagal disimpan: ${error.message}. Hubungi peneliti sebelum melanjutkan.`;
        feedback.className = 'feedback error';
        finishBtn.disabled = true;
        nextPuzzleBtn.disabled = true;
        return;
      }
    }

    finishBtn.disabled = S.sessionExpired;
    tryAgainBtn.disabled = S.sessionExpired;
    CA.updatePrevPuzzleButtonState();
    CA.updateNextPuzzleButtonState();
    CA.updateNextPuzzleButtonLabel();

    if (!S.startTimeMs) {
      S.startTimeMs = Date.now();
      S.sessionExpired = false;
    }

    CA.applyTimerUIVisibility();
    if (!S.sessionExpired && !S.setCompleted) {
      CA.startTimer();
    } else {
      CA.updateTimerLabel();
    }

    CA.saveCurrentPuzzleToCache();
    CA.saveState();
  }

  // Reconstructs the screen from a previously saved state (page refresh)
  function resumeAttempt(saved) {
    if (saved.puzzleSessionCache) {
      S.puzzleSessionCache.clear();
      for (const [k, v] of Object.entries(saved.puzzleSessionCache)) {
        S.puzzleSessionCache.set(k, v);
      }
    }
    S.currentPuzzleId = saved.puzzleId;
    S.currentPuzzleData = saved.puzzle;
    S.finished = Boolean(saved.finished);
    S.finishedElapsedMs = saved.finishedElapsedMs;
    S.finishedPerLine = saved.finishedPerLine;
    S.finishedExplanation = saved.finishedExplanation || null;
    S.pendingRatingAttemptId = saved.pendingRatingAttemptId || null;
    S.pausedAtMs = saved.pausedAtMs || null;
    S.startTimeMs = saved.startTimeMs || S.startTimeMs;
    S.sessionExpired = Boolean(saved.sessionExpired);
    S.setCompleted = Boolean(saved.setCompleted);

    if (S.timeLimitMinutes && S.startTimeMs && !S.setCompleted) {
      if (Date.now() - S.startTimeMs >= S.timeLimitMinutes * 60 * 1000) {
        S.sessionExpired = true;
      }
    }

    startScreen.classList.add('hidden');
    puzzleScreen.classList.remove('hidden');
    activePlayerLabel.textContent = `Peserta: ${S.playerName}`;
    activePuzzleTypeLabel.textContent =
      saved.puzzle && saved.puzzle.type && saved.puzzle.type !== 'uncategorized' ? CA.humanizeType(saved.puzzle.type) : '';
    CA.applyMode(saved.puzzle ? saved.puzzle.mode : 'arrange');
    if (saved.puzzle) {
      CA.renderDescription(saved.puzzle.description);
      const cached = S.puzzleSessionCache.get(saved.puzzleId);
      const avail = cached ? cached.availableOrder : saved.availableOrder;
      const sol = cached ? cached.solutionOrder : saved.solutionOrder;
      CA.renderTiles(saved.puzzle.lines, avail, sol);
    }

    CA.updateNextPuzzleButtonLabel();
    CA.updateNextPuzzleButtonState();
    CA.updatePrevPuzzleButtonState();
    CA.applyTimerUIVisibility();

    if (S.finished) {
      finishBtn.disabled = true;
      tryAgainBtn.disabled = S.sessionExpired || S.setCompleted;
      if (S.sessionExpired || S.setCompleted || !CA.hasNextPuzzle()) {
        nextPuzzleBtn.textContent = 'Kembali ke Menu Awal';
      }
      CA.revealIndentation();
      for (const li of solutionList.children) {
        const id = Number(li.dataset.id);
        if (S.finishedPerLine && Object.prototype.hasOwnProperty.call(S.finishedPerLine, id)) {
          li.classList.add(S.finishedPerLine[id] ? 'correct' : 'incorrect');
        }
      }
      feedback.textContent = saved.feedbackText || '';
      feedback.className = saved.feedbackClass || 'feedback';
      CA.showExplanation(S.finishedExplanation);

      if (S.setCompleted) {
        CA.stopTimer();
        const displayLabel = CA.formatElapsed(S.finishedElapsedMs || 0);
        timerLabel.textContent = S.timeLimitMinutes
          ? `${displayLabel} / ${S.timeLimitMinutes}:00`
          : displayLabel;
        timerLabel.classList.remove('timeout');
      } else if (!S.sessionExpired) {
        CA.startTimer();
      } else {
        CA.stopTimer();
        CA.updateTimerLabel();
      }

      if (S.reviewMode && saved.pendingRatingAttemptId) {
        CA.showRatingDialog(saved.pendingRatingAttemptId);
      }
    } else {
      if (S.sessionExpired) {
        CA.handleSessionTimeout();
      } else {
        finishBtn.disabled = false;
        tryAgainBtn.disabled = false;
        clearFeedback();
        CA.startTimer();
      }
    }
  }

  // ---- Finish / Try Again / Next Puzzle ----

  function clearFeedback() {
    feedback.textContent = '';
    feedback.className = 'feedback';
    CA.hideExplanation();
    for (const li of [...availableList.children, ...solutionList.children]) {
      li.classList.remove('correct', 'incorrect');
    }
  }

  async function submitAttempt(submissionType = 'manual') {
    if (!S.currentPuzzleId || S.finished || S.submissionInProgress || S.puzzleLoading || S.setEndInProgress || S.setEndUncertain || S.setSessionStatus !== 'active') return;
    S.submissionInProgress = true;
    CA.updateResearchControls();
    const submittedSessionId = S.setSessionId;
    try {
      await performAttemptSubmission(submissionType, submittedSessionId);
    } finally {
      S.submissionInProgress = false;
      CA.updateResearchControls();
    }
  }

  async function performAttemptSubmission(submissionType, submittedSessionId) {

    S.finished = true;
    finishBtn.disabled = true;
    const elapsedMs = S.startTimeMs ? Math.max(0, Date.now() - S.startTimeMs) : 0;
    CA.updateTimerLabel();

    const order = [...solutionList.children].map((li) => Number(li.dataset.id));

    let result;
    try {
      const res = await fetch(`/api/puzzles/${encodeURIComponent(S.currentPuzzleId)}/check`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ order, timeMs: elapsedMs, submissionType, setSessionId: submittedSessionId }),
      });
      if (!res.ok) throw new Error('Server returned an error');
      result = await res.json();
      if (submittedSessionId !== S.setSessionId) return;
    } catch (err) {
      console.error('Check submission failed:', err);
      feedback.textContent = 'Terjadi kesalahan saat memeriksa jawaban Anda. Percobaan Anda belum dicatat.';
      feedback.className = 'feedback error';
      if (submissionType === 'timeout' || (S.timeLimitMinutes && elapsedMs >= S.timeLimitMinutes * 60 * 1000)) {
        S.sessionExpired = true;
        finishBtn.disabled = true;
        tryAgainBtn.disabled = true;
        nextPuzzleBtn.textContent = 'Kembali ke Menu Awal';
        nextPuzzleBtn.disabled = false;
        S.finished = true;
        CA.stopTimer();
        CA.saveState();
        return;
      }
      finishBtn.disabled = false;
      S.finished = false;
      CA.startTimer();
      return;
    }

    for (const li of [...availableList.children, ...solutionList.children]) {
      li.classList.remove('correct', 'incorrect');
    }
    CA.revealIndentation();
    for (const li of solutionList.children) {
      const id = Number(li.dataset.id);
      if (Object.prototype.hasOwnProperty.call(result.perLine, id)) {
        li.classList.add(result.perLine[id] ? 'correct' : 'incorrect');
      }
    }

    S.finishedElapsedMs = elapsedMs;
    S.finishedPerLine = result.perLine;
    S.finishedExplanation = result.explanation || null;
    CA.showExplanation(S.finishedExplanation);

    const elapsedSeconds = (elapsedMs / 1000).toFixed(1);
    if (result.correct) {
      feedback.textContent = `Benar! Selesai dalam ${elapsedSeconds} detik. Hasil Anda telah dicatat.`;
      feedback.className = 'feedback success';
    } else {
      let message = `${result.correctPositions} dari ${result.total} baris berada di posisi yang benar. `;
      if (result.wrongLines > 0) {
        message += `${CA.describeWrongLines(result.wrongLines, S.currentPuzzleData && S.currentPuzzleData.mode)} `;
      }
      if (submissionType === 'timeout') {
        message += `Batas waktu tercapai (${elapsedSeconds} detik). Hasil Anda telah dicatat.`;
      } else {
        message += `Waktu: ${elapsedSeconds} detik. Hasil Anda telah dicatat.`;
      }
      feedback.textContent = message;
      feedback.className = 'feedback error';
    }

    // Simpan hasil pengerjaan soal ini ke cache sebelum mengecek status seluruh soal
    CA.saveCurrentPuzzleToCache(result.correct);
    CA.saveState();

    if (submissionType === 'timeout' || S.sessionExpired || (S.timeLimitMinutes && elapsedMs >= S.timeLimitMinutes * 60 * 1000)) {
      await CA.endResearchSet('timed_out');
      S.sessionExpired = true;
      CA.stopTimer();
      finishBtn.disabled = true;
      tryAgainBtn.disabled = true;
      prevPuzzleBtn.disabled = true;
      nextPuzzleBtn.textContent = 'Kembali ke Menu Awal';
      nextPuzzleBtn.disabled = false;
      if (!feedback.textContent.includes('Sesi ujian telah berakhir')) {
        feedback.textContent += ' Sesi ujian telah berakhir.';
      }
    } else if (result.correct && CA.areAllPuzzlesCompleted()) {
      await CA.endResearchSet('completed');
      S.setCompleted = true;
      CA.stopTimer();
      finishBtn.disabled = true;
      tryAgainBtn.disabled = true;
      prevPuzzleBtn.disabled = true;
      nextPuzzleBtn.textContent = 'Kembali ke Menu Awal';
      nextPuzzleBtn.disabled = false;
      const finalDisplay = CA.formatElapsed(elapsedMs);
      timerLabel.textContent = S.timeLimitMinutes
        ? `${finalDisplay} / ${S.timeLimitMinutes}:00`
        : finalDisplay;
      timerLabel.classList.remove('timeout');
      feedback.textContent += ' Anda telah menyelesaikan semua soal dalam set ini!';
    } else {
      tryAgainBtn.disabled = false;
      CA.updateNextPuzzleButtonState();
      CA.updateNextPuzzleButtonLabel();
      prevPuzzleBtn.disabled = !CA.hasPrevPuzzle();
      if (result.correct && !CA.hasNextPuzzle() && !CA.areAllPuzzlesCompleted()) {
        const completedCount = CA.getCompletedPuzzlesCount();
        const totalCount = S.puzzleList ? S.puzzleList.length : 0;
        feedback.textContent += ` Anda telah menyelesaikan soal ini (${completedCount}/${totalCount} soal selesai). Masih ada soal yang belum Anda selesaikan, gunakan tombol Soal Sebelumnya jika ingin mengerjakannya.`;
      }
      // Continue session timer while participant reviews result
      CA.startTimer();
    }

    CA.saveCurrentPuzzleToCache(result.correct);
    CA.saveState();

    if (S.reviewMode && result.attemptId && (result.correct || submissionType === 'timeout')) {
      CA.showRatingDialog(result.attemptId);
    }
  }

  finishBtn.addEventListener('click', () => {
    if (!S.currentPuzzleId || S.finished || S.sessionExpired) return;
    submitAttempt('manual');
  });

  Object.assign(CA, {
    beginAttempt, resumeAttempt, clearFeedback, submitAttempt,
  });
})();
