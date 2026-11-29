// Handler request HTTP: endpoint API dan file statis.
'use strict';

const path = require('path');
const crypto = require('crypto');
const { URL } = require('url');
const {
  PUBLIC_DIR, REVIEW_MODE, PLAYER_NAME,
} = require('./config');
const state = require('./state');
const puzzles = require('./puzzles');
const grading = require('./grading');
const attemptLog = require('./attempt-log');
const researchEvents = require('./research-events');
const session = require('./session');
const httpUtils = require('./http-utils');

// ---- Router ---------------------------------------------------------------

const handleRequest = async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const pathname = decodeURIComponent(url.pathname);

  try {
    // GET /api/puzzle-sets -> available direct puzzle-set folders
    if (req.method === 'GET' && pathname === '/api/puzzle-sets') {
      return httpUtils.sendJson(res, 200, puzzles.discoverPuzzleSets());
    }

    // POST /api/research/session/link -> bind this CodeArrange run to a sensor folder.
    if (req.method === 'POST' && pathname === '/api/research/session/link') {
      if (state.researchSetOpen) {
        return httpUtils.sendJson(res, 409, { error: 'Sesi sensor tidak dapat diganti saat set soal sedang berjalan.' });
      }
      let body;
      try {
        body = await httpUtils.readJsonBody(req);
      } catch (e) {
        return httpUtils.sendJson(res, 400, { error: 'JSON sesi penelitian tidak valid.' });
      }
      const sessionId = typeof body.sessionId === 'string' ? body.sessionId.trim() : '';
      if (state.setSessionStatus === 'active') {
        return httpUtils.sendJson(res, 409, { error: 'Sesi sensor tidak dapat diganti saat set sedang berjalan.' });
      }
      if (!sessionId) return httpUtils.sendJson(res, 400, { error: 'Masukkan ID sesi sensor terlebih dahulu.' });
      if (!researchEvents.researchSessionDirectory(sessionId)) {
        return httpUtils.sendJson(res, 404, { error: 'Folder sesi sensor tidak ditemukan. Periksa ID dan folder sesi.' });
      }
      const previousId = state.linkedResearchSessionId;
      state.linkedResearchSessionId = sessionId;
      try {
        researchEvents.writeResearchEvent({ eventType: 'session_linked', eventTimeMs: Date.now(), puzzleSet: '' });
        state.researchStudyEnded = false;
      } catch (error) {
        state.linkedResearchSessionId = previousId;
        return httpUtils.sendJson(res, 500, { error: `Tidak dapat menulis event ke folder sesi: ${error.message}` });
      }
      return httpUtils.sendJson(res, 200, { ok: true, sessionId: state.linkedResearchSessionId });
    }

    // POST /api/research/events -> append a browser-originated study event.
    if (req.method === 'POST' && pathname === '/api/research/events') {
      if (!state.linkedResearchSessionId) {
        return httpUtils.sendJson(res, 409, { error: 'Hubungkan ID sesi sensor sebelum merekam event penelitian.' });
      }
      let body;
      try {
        body = await httpUtils.readJsonBody(req);
      } catch (e) {
        return httpUtils.sendJson(res, 400, { error: 'JSON event penelitian tidak valid.' });
      }
      const eventType = body.eventType;
      if (session.wrongSetSession(body.setSessionId)) {
        return httpUtils.sendJson(res, 409, { error: 'Event berasal dari sesi set yang sudah berganti.' });
      }
      if (!['set_started', 'puzzle_started', 'rating_started', 'rating_ended', 'set_ended', 'study_ended'].includes(eventType)) {
        return httpUtils.sendJson(res, 400, { error: 'Jenis event penelitian tidak dikenal.' });
      }
      const eventTimeMs = Date.now();
      if (eventType === 'set_started' && state.researchSetOpen) {
        return httpUtils.sendJson(res, 409, { error: 'Set sebelumnya belum ditutup.' });
      }
      if (eventType === 'study_ended' && (state.researchSetOpen || state.setSessionStatus === 'active')) {
        return httpUtils.sendJson(res, 409, { error: 'Tutup set aktif sebelum mengakhiri penelitian.' });
      }
      if (state.researchStudyEnded) {
        return httpUtils.sendJson(res, 409, { error: 'Sesi penelitian ini sudah diakhiri.' });
      }
      if (eventType === 'puzzle_started' && !state.researchSetOpen) {
        return httpUtils.sendJson(res, 409, { error: 'Set soal belum ditandai mulai.' });
      }
      if (eventType === 'set_ended') {
        try {
          return httpUtils.sendJson(res, 200, session.closeActiveSet(String(body.outcome || 'interrupted')));
        } catch (error) {
          return httpUtils.sendJson(res, 500, { error: `Event penelitian gagal disimpan: ${error.message}` });
        }
      }
      if (['set_started', 'puzzle_started'].includes(eventType) && state.setSessionStatus === 'ended') {
        return httpUtils.sendJson(res, 409, { error: 'Set sudah ditutup. Pilih set baru dari menu awal.' });
      }
      let puzzle = null;
      if (eventType === 'puzzle_started') {
        puzzle = puzzles.findPuzzleById(String(body.puzzleId || ''));
        if (!puzzle) return httpUtils.sendJson(res, 404, { error: 'Soal untuk event tidak ditemukan.' });
      }
      try {
        researchEvents.writeResearchEvent({
          eventType,
          eventTimeMs,
          puzzleSet: state.activePuzzleSetKey,
          puzzleId: puzzle ? puzzle.id : '',
          puzzleTitle: puzzle ? puzzle.title : '',
          outcome: typeof body.outcome === 'string' ? body.outcome.slice(0, 40) : '',
        });
      } catch (error) {
        return httpUtils.sendJson(res, 500, { error: `Event penelitian gagal disimpan: ${error.message}` });
      }
      if (eventType === 'set_started') state.researchSetOpen = true;
      if (eventType === 'set_ended' || eventType === 'study_ended') state.researchSetOpen = false;
      if (eventType === 'study_ended') state.researchStudyEnded = true;
      return httpUtils.sendJson(res, 200, { ok: true, sessionId: state.linkedResearchSessionId });
    }

    // Close a set without grading its unfinished draft. Retries target one generation.
    if (req.method === 'POST' && pathname === '/api/session/end-set') {
      let body;
      try { body = await httpUtils.readJsonBody(req); }
      catch { return httpUtils.sendJson(res, 400, { error: 'JSON penutupan set tidak valid.' }); }
      if (!body || typeof body !== 'object' || typeof body.setSessionId !== 'string' || !body.setSessionId) {
        return httpUtils.sendJson(res, 400, { error: 'ID sesi set wajib disertakan.' });
      }
      if (state.endedSetSessions.has(body.setSessionId)) {
        return httpUtils.sendJson(res, 200, state.endedSetSessions.get(body.setSessionId));
      }
      if (session.wrongSetSession(body.setSessionId) || state.setSessionStatus !== 'active') {
        return httpUtils.sendJson(res, 409, { error: 'Tidak ada sesi set aktif yang cocok.' });
      }
      const outcome = body.outcome || 'stopped_manually';
      if (!['stopped_manually', 'completed', 'timed_out', 'interrupted'].includes(outcome)) {
        return httpUtils.sendJson(res, 400, { error: 'Alasan penutupan set tidak valid.' });
      }
      if (outcome === 'stopped_manually' && (state.sessionPausedAtMs !== null || state.pendingReviewAttemptId !== null)) {
        return httpUtils.sendJson(res, 409, { error: 'Selesaikan rating sebelum mengakhiri set.' });
      }
      if (body.puzzleId && !puzzles.findPuzzleById(String(body.puzzleId))) {
        return httpUtils.sendJson(res, 400, { error: 'Soal tidak termasuk set aktif.' });
      }
      try {
        return httpUtils.sendJson(res, 200, session.closeActiveSet(outcome, String(body.puzzleId || '')));
      } catch (error) {
        return httpUtils.sendJson(res, 500, { error: `Penanda akhir set gagal disimpan: ${error.message}` });
      }
    }

    // POST /api/session/select-set -> switch sets from the home screen
    if (req.method === 'POST' && pathname === '/api/session/select-set') {
      if (state.researchSetOpen) {
        return httpUtils.sendJson(res, 409, { error: 'Set sebelumnya belum ditutup.' });
      }
      if (state.sessionPausedAtMs !== null) {
        return httpUtils.sendJson(res, 409, { error: 'Tidak dapat mengganti set saat dialog rating masih aktif.' });
      }
      let body;
      try {
        body = await httpUtils.readJsonBody(req);
      } catch (e) {
        return httpUtils.sendJson(res, 400, { error: 'Invalid JSON body' });
      }
      if (state.setSessionStatus === 'active' || state.researchSetOpen || state.pendingReviewAttemptId !== null) {
        return httpUtils.sendJson(res, 409, { error: 'Akhiri set dan selesaikan rating sebelum memilih set lain.' });
      }
      if (state.researchStudyEnded) {
        return httpUtils.sendJson(res, 409, { error: 'Sesi penelitian sudah diakhiri. Hubungkan sesi sensor baru terlebih dahulu.' });
      }
      const selected = puzzles.resolveSelectablePuzzleSet(body.puzzleSet);
      if (!selected) {
        return httpUtils.sendJson(res, 400, { error: 'Puzzle set tidak valid.' });
      }
      state.activePuzzleSetKey = selected.key;
      state.activePuzzlesDir = selected.dir;
      session.resetSession();
      state.setSessionId = crypto.randomUUID();
      state.setSessionStatus = 'idle';
      return httpUtils.sendJson(res, 200, {
        ok: true,
        ...session.sessionState(),
        puzzleSet: state.activePuzzleSetKey,
        setConfig: puzzles.loadActiveSetConfig(),
        puzzleCount: puzzles.loadAllPuzzles().length,
      });
    }

    // GET /api/config  -> the locked player name, active puzzle set, review mode, and session state
    if (req.method === 'GET' && pathname === '/api/config') {
      const setConfig = puzzles.loadActiveSetConfig();
      return httpUtils.sendJson(res, 200, {
        playerName: PLAYER_NAME,
        puzzleSet: state.activePuzzleSetKey,
        setConfig,
        reviewMode: REVIEW_MODE,
        sessionStartedAtMs: state.sessionStartedAtMs,
        sessionDeadlineMs: state.sessionDeadlineMs,
        sessionPausedAtMs: state.sessionPausedAtMs,
        researchSessionId: state.linkedResearchSessionId,
        researchStudyEnded: state.researchStudyEnded,
        researchSetOpen: state.researchSetOpen,
        pendingReviewAttemptId: state.pendingReviewAttemptId,
        ...session.sessionState(),
      });
    }

    // POST /api/session/reset  -> reset the active session timer (e.g. going back to start)
    if (req.method === 'POST' && pathname === '/api/session/reset') {
      if (state.setSessionStatus === 'active' || state.researchSetOpen) {
        return httpUtils.sendJson(res, 409, { error: 'Set aktif harus ditutup melalui Akhiri set.' });
      }
      session.resetSession();
      return httpUtils.sendJson(res, 200, { ok: true });
    }

    // GET /api/puzzles  -> [{id, title, type, description}, ...]
    if (req.method === 'GET' && pathname === '/api/puzzles') {
      const list = puzzles.loadAllPuzzles().map(({ id, title, type, mode, description }) => ({ id, title, type, mode, description }));
      return httpUtils.sendJson(res, 200, list);
    }

    // POST /api/puzzles/:id/check  -> grade a submitted line order
    let match = pathname.match(/^\/api\/puzzles\/([^/]+)\/check$/);
    if (req.method === 'POST' && match) {
      let body;
      try {
        body = await httpUtils.readJsonBody(req);
      } catch (e) {
        return httpUtils.sendJson(res, 400, { error: 'Invalid JSON body' });
      }
      if (session.wrongSetSession(body.setSessionId) || state.setSessionStatus !== 'active' || state.researchStudyEnded) {
        return httpUtils.sendJson(res, 409, { error: 'Sesi set tidak aktif. Pilih set baru dari menu awal.' });
      }
      const puzzle = puzzles.findPuzzleById(match[1]);
      if (!puzzle) return httpUtils.sendJson(res, 404, { error: 'Puzzle not found' });
      // A check arriving while the clock is still frozen (e.g. the rating
      // request never got through) means the player has moved on: unfreeze
      // before measuring elapsed time, so it excludes the frozen period.
      session.resumeSession(Date.now());
      const nowMs = Date.now();
      const result = grading.gradeSubmission(puzzle, body.order);

      const timeLimitMs = puzzles.getActiveSetTimeLimitMs();
      let timeSeconds;
      let isTimeout = body.submissionType === 'timeout';

      if (state.sessionStartedAtMs !== null) {
        const elapsedMs = Math.max(0, nowMs - state.sessionStartedAtMs);
        if (state.sessionDeadlineMs !== null && nowMs >= state.sessionDeadlineMs) {
          isTimeout = true;
        }
        timeSeconds = isTimeout && timeLimitMs ? timeLimitMs / 1000 : elapsedMs / 1000;
      } else {
        const timeMs = Number(body.timeMs);
        timeSeconds = Number.isFinite(timeMs) && timeMs >= 0 ? timeMs / 1000 : 0;
      }
      const submissionType = isTimeout ? 'timeout' : 'manual';

      try {
        const attemptId = attemptLog.logAttempt({
          name: PLAYER_NAME,
          puzzleSet: state.activePuzzleSetKey,
          puzzleId: puzzle.id,
          puzzleTitle: puzzle.title,
          timeSeconds,
          submissionType,
          correct: result.correct,
          correctPositions: result.correctPositions,
          total: result.total,
          timestampMs: nowMs,
        });
        // Only handed back when the server is running in review mode -- it's
        // how the client later identifies which row to attach a rating to. A
        // non-review server never exposes it, so a rating can never reach the
        // log for that kind of session even if someone tried calling the
        // rating endpoint directly (that endpoint also checks REVIEW_MODE).
        if (REVIEW_MODE) {
          result.attemptId = attemptId;
          if (result.correct || isTimeout) state.pendingReviewAttemptId = attemptId;
          // The rating dialog is about to open on the client: freeze the
          // exam clock while it is. Only pause when the dialog will actually
          // appear — i.e. correct answer or timeout. Wrong-answer submissions
          // no longer show the rating dialog, so pausing would leave the clock
          // frozen. (Timeout is already a no-op because the session already
          // expired, so we only need to check result.correct here.)
          if (!isTimeout && result.correct) session.pauseSession(nowMs);
        }
      } catch (logErr) {
        // Logging failures shouldn't break grading for the learner.
        console.error('Failed to write attempt log:', logErr);
      }

      return httpUtils.sendJson(res, 200, result);
    }

    // POST /api/attempts/:attemptId/rating  -> attach a 1-10 rating to an
    // already-logged attempt (review mode only) and unfreeze the exam clock
    match = pathname.match(/^\/api\/attempts\/([^/]+)\/rating$/);
    if (req.method === 'POST' && match) {
      if (!REVIEW_MODE) {
        return httpUtils.sendJson(res, 403, { error: 'This server is not running in review mode.' });
      }
      let body;
      try {
        body = await httpUtils.readJsonBody(req);
      } catch (e) {
        return httpUtils.sendJson(res, 400, { error: 'Invalid JSON body' });
      }
      const rating = Number(body.rating);
      if (session.wrongSetSession(body.setSessionId)) {
        return httpUtils.sendJson(res, 409, { error: 'Rating berasal dari sesi set yang sudah berganti.' });
      }
      if (!Number.isInteger(rating) || rating < 1 || rating > 10) {
        return httpUtils.sendJson(res, 400, { error: 'rating must be an integer from 1 to 10' });
      }
      // A failed write leaves the dialog open for retry and the exam paused.
      const updated = attemptLog.updateAttemptRating(match[1], rating);
      if (!updated) {
        return httpUtils.sendJson(res, 404, { error: 'Attempt not found.', sessionStartedAtMs: state.sessionStartedAtMs, sessionDeadlineMs: state.sessionDeadlineMs });
      }
      session.resumeSession(Date.now());
      if (state.pendingReviewAttemptId === match[1]) state.pendingReviewAttemptId = null;
      return httpUtils.sendJson(res, 200, { ok: true, sessionStartedAtMs: state.sessionStartedAtMs, sessionDeadlineMs: state.sessionDeadlineMs });
    }

    // GET /api/puzzles/:id  -> puzzle detail (solution stripped, lines shuffled)
    match = pathname.match(/^\/api\/puzzles\/([^/]+)$/);
    if (req.method === 'GET' && match) {
      const requestedSession = url.searchParams.get('setSessionId');
      if ((requestedSession !== null && session.wrongSetSession(requestedSession)) || state.setSessionStatus === 'ended' || state.researchStudyEnded) {
        return httpUtils.sendJson(res, 409, { error: 'Set sudah ditutup atau berganti. Pilih set dari menu awal.' });
      }
      const puzzle = puzzles.findPuzzleById(match[1]);
      if (!puzzle) return httpUtils.sendJson(res, 404, { error: 'Puzzle not found' });
      // Loading a puzzle means the player moved on from any rating dialog.
      session.resumeSession(Date.now());
      const timeLimitMs = puzzles.getActiveSetTimeLimitMs();
      // Start session on first puzzle load if not already started
      if (state.sessionStartedAtMs === null) {
        state.sessionStartedAtMs = Date.now();
        state.sessionDeadlineMs = timeLimitMs === null ? null : state.sessionStartedAtMs + timeLimitMs;
      }
      state.setSessionStatus = 'active';
      return httpUtils.sendJson(res, 200, { ...puzzles.toClientPuzzle(puzzle), ...session.sessionState() });
    }

    // Static files (index.html, styles.css, app.js, ...)
    if (req.method === 'GET') {
      let filePath = pathname === '/' ? '/index.html' : pathname;
      filePath = path.normalize(filePath).replace(/^(\.\.[/\\])+/, '');
      const fullPath = path.join(PUBLIC_DIR, filePath);
      if (!fullPath.startsWith(PUBLIC_DIR)) {
        res.writeHead(403);
        return res.end('Forbidden');
      }
      return httpUtils.sendFile(res, fullPath);
    }

    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end('Not found');
  } catch (err) {
    console.error(err);
    httpUtils.sendJson(res, 500, { error: 'Internal server error' });
  }
};

Object.assign(module.exports, {
  handleRequest,
});
