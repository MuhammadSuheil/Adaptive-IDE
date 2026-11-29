// Cache per soal dan penyimpanan state di sessionStorage (resume setelah refresh).
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    availableList, solutionList, feedback,
  } = CA.dom;
  const S = CA.state;

  function saveCurrentPuzzleToCache(isCorrectOverride) {
    if (!S.currentPuzzleId || !S.currentPuzzleData) return;
    const isCorrect = typeof isCorrectOverride === 'boolean'
      ? isCorrectOverride
      : (S.finishedPerLine ? Object.values(S.finishedPerLine).every(Boolean) : false);

    S.puzzleSessionCache.set(S.currentPuzzleId, {
      puzzleId: S.currentPuzzleId,
      puzzle: S.currentPuzzleData,
      availableOrder: [...availableList.children].map((li) => Number(li.dataset.id)),
      solutionOrder: [...solutionList.children].map((li) => Number(li.dataset.id)),
      finished: S.finished,
      correct: isCorrect,
      finishedElapsedMs: S.finishedElapsedMs,
      finishedPerLine: S.finishedPerLine,
      finishedExplanation: S.finishedExplanation,
      pendingRatingAttemptId: S.pendingRatingAttemptId,
      feedbackText: feedback.textContent,
      feedbackClass: feedback.className,
    });
  }

  function areAllPuzzlesCompleted() {
    if (!S.puzzleList || S.puzzleList.length === 0) return false;
    return S.puzzleList.every((p) => {
      const cached = S.puzzleSessionCache.get(p.id);
      return cached && cached.finished && cached.correct;
    });
  }

  function getCompletedPuzzlesCount() {
    if (!S.puzzleList || S.puzzleList.length === 0) return 0;
    return S.puzzleList.filter((p) => {
      const cached = S.puzzleSessionCache.get(p.id);
      return cached && cached.finished && cached.correct;
    }).length;
  }

  // ---- Resuming after a page refresh (sessionStorage) --------------------
  //
  // sessionStorage is scoped to this browser tab and cleared when the tab
  // closes -- exactly the lifetime a "don't lose my progress on refresh,
  // but don't resurrect it days later in a new tab" feature wants, so
  // there's no need to reach for anything heavier (a server-side session,
  // localStorage with manual expiry, etc). Everything needed to fully
  // reconstruct the screen is saved: which puzzle, its exact line data as
  // originally fetched (so a resume doesn't get a *different* random
  // shuffle or different disambiguation tags than what the player was
  // looking at), the current arrangement in both lists, the original start
  // time (so the timer just keeps counting real elapsed time straight
  // through the refresh), and the finished/graded state if Finish was
  // already clicked.

  const STORAGE_KEY = 'codeArrange:puzzleState';

  function saveState() {
    if (!S.currentPuzzleId || !S.currentPuzzleData) return;
    saveCurrentPuzzleToCache();
    const cacheObj = {};
    for (const [k, v] of S.puzzleSessionCache.entries()) {
      cacheObj[k] = v;
    }
    const state = {
      setSessionId: S.setSessionId,
      pendingManualEnd: S.setEndUncertain || S.setEndInProgress,
      puzzleSet: S.activePuzzleSet,
      puzzleId: S.currentPuzzleId,
      puzzleSessionCache: cacheObj,
      puzzle: S.currentPuzzleData,
      availableOrder: [...availableList.children].map((li) => Number(li.dataset.id)),
      solutionOrder: [...solutionList.children].map((li) => Number(li.dataset.id)),
      startTimeMs: S.startTimeMs,
      finished: S.finished,
      sessionExpired: S.sessionExpired,
      setCompleted: S.setCompleted,
      finishedElapsedMs: S.finishedElapsedMs,
      finishedPerLine: S.finishedPerLine,
      finishedExplanation: S.finishedExplanation,
      pendingRatingAttemptId: S.pendingRatingAttemptId,
      pausedAtMs: S.pausedAtMs,
      feedbackText: feedback.textContent,
      feedbackClass: feedback.className,
    };
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (e) {
      // sessionStorage unavailable (private-mode quirks, quota, etc) --
      // persistence is a nice-to-have, so fail silently rather than
      // breaking the puzzle itself over it.
    }
  }

  function loadSavedState() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (e) {
      return null;
    }
  }

  function clearSavedState() {
    try {
      sessionStorage.removeItem(STORAGE_KEY);
    } catch (e) {
      // nothing to do if storage isn't available
    }
  }

  Object.assign(CA, {
    saveCurrentPuzzleToCache, areAllPuzzlesCompleted, getCompletedPuzzlesCount, saveState,
    loadSavedState, clearSavedState,
  });
})();
