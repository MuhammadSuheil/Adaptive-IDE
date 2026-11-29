// Dialog rating kesulitan (mode review).
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    feedback, ratingModal, ratingFeedback, ratingButtons,
  } = CA.dom;
  const S = CA.state;

  // ---- Rating dialog (review mode) ------------------------------------
  //
  // Shown after Finish (including timeout) when the server was started with
  // --review (reviewMode, set once from /api/config). Clicking a number
  // posts straight to the server; there is no separate "submit" step and no
  // skip button so the rating is captured reliably. The exam timer is paused
  // while this dialog is open.

  for (let i = 1; i <= 10; i++) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = String(i);
    btn.addEventListener('click', () => submitRating(i));
    ratingButtons.appendChild(btn);
  }

  async function showRatingDialog(attemptId) {
    S.pendingRatingAttemptId = attemptId;
    CA.updateResearchControls();
    S.ratingStartMarked = false;
    ratingFeedback.textContent = feedback.textContent;
    ratingFeedback.className = feedback.className;
    ratingModal.classList.remove('hidden');

    // Freeze client-side timer while rating dialog is open (if not expired)
    if (S.startTimeMs && S.setSessionStatus === 'active' && !S.sessionExpired && !S.setCompleted) {
      CA.stopTimer();
      S.pausedAtMs = Date.now();
    }
    CA.saveState();
    if (S.researchSessionId) {
      try {
        await CA.recordResearchEvent('rating_started', { attemptId });
        S.ratingStartMarked = true;
      } catch (error) {
        ratingFeedback.textContent += ` Penanda rating gagal disimpan: ${error.message}. Pilih rating untuk mencoba lagi.`;
        ratingFeedback.className = 'feedback error';
      }
    }
  }

  function hideRatingDialog() {
    S.pendingRatingAttemptId = null;
    CA.updateResearchControls();
    ratingModal.classList.add('hidden');

    // Unfreeze client-side timer if exam is still active
    if (S.pausedAtMs && S.setSessionStatus === 'active' && !S.sessionExpired && !S.setCompleted) {
      const pausedDuration = Math.max(0, Date.now() - S.pausedAtMs);
      S.pausedAtMs = null;
      if (S.startTimeMs) {
        S.startTimeMs += pausedDuration;
      }
      CA.startTimer();
      CA.updateTimerLabel();
    }
    CA.saveState();
  }

  async function submitRating(rating) {
    const attemptId = S.pendingRatingAttemptId;
    if (!attemptId || S.ratingSaveInProgress) return;
    S.ratingSaveInProgress = true;
    try {
      if (S.researchSessionId && !S.ratingStartMarked) {
        try {
          await CA.recordResearchEvent('rating_started', { attemptId });
          S.ratingStartMarked = true;
        } catch (error) {
          ratingFeedback.textContent = `Penanda rating gagal disimpan: ${error.message}. Coba lagi.`;
          ratingFeedback.className = 'feedback error';
          return;
        }
      }
      try {
        const res = await fetch(`/api/attempts/${encodeURIComponent(attemptId)}/rating`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ rating, setSessionId: S.setSessionId }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Rating gagal disimpan.');
        if (data.sessionStartedAtMs) {
          S.startTimeMs = data.sessionStartedAtMs;
          S.pausedAtMs = null;
        }
      } catch (err) {
        ratingFeedback.textContent = `${err.message} Pilih rating lagi untuk mencoba ulang.`;
        ratingFeedback.className = 'feedback error';
        return;
      }
      if (S.researchSessionId) {
        try { await CA.recordResearchEvent('rating_ended', { attemptId }); }
        catch (error) {
          ratingFeedback.textContent = `Penanda akhir rating gagal disimpan: ${error.message}. Coba lagi.`;
          ratingFeedback.className = 'feedback error';
          return;
        }
      }
      hideRatingDialog();
    } finally {
      S.ratingSaveInProgress = false;
      CA.updateResearchControls();
    }
  }

  Object.assign(CA, {
    showRatingDialog,
  });
})();
