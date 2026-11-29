// Siklus sesi set: status, penutupan set, jeda/lanjut timer.
'use strict';

const state = require('./state');
const puzzles = require('./puzzles');
const researchEvents = require('./research-events');

function sessionState() {
  return { setSessionId: state.setSessionId, setSessionStatus: state.setSessionStatus };
}

function wrongSetSession(id) {
  return id !== undefined && id !== state.setSessionId;
}

function closeActiveSet(outcome, puzzleId = '') {
  if (state.endedSetSessions.has(state.setSessionId)) return state.endedSetSessions.get(state.setSessionId);
  const endedAtMs = Date.now();
  if (state.linkedResearchSessionId && state.researchSetOpen) {
    const puzzle = puzzleId ? puzzles.findPuzzleById(puzzleId) : null;
    researchEvents.writeResearchEvent({ eventType: 'set_ended', eventTimeMs: endedAtMs, outcome,
      puzzleId: puzzle ? puzzle.id : '', puzzleTitle: puzzle ? puzzle.title : '' });
  }
  // Commit lifecycle state only after the event append succeeds.
  state.researchSetOpen = false;
  state.setSessionStatus = 'ended';
  resetSession();
  const result = { ok: true, ...sessionState(), outcome, endedAtMs };
  state.endedSetSessions.set(state.setSessionId, result);
  return result;
}

function resetSession() {
  state.sessionStartedAtMs = null;
  state.sessionDeadlineMs = null;
  state.sessionPausedAtMs = null;
}

// Freezes the session clock. Does nothing if there's no active session, it
// is already frozen, or the time limit has already passed (an expired
// session must stay expired -- pausing then resuming must never revive it).
function pauseSession(nowMs) {
  if (state.sessionStartedAtMs === null || state.sessionPausedAtMs !== null) return false;
  if (state.sessionDeadlineMs !== null && nowMs >= state.sessionDeadlineMs) return false;
  state.sessionPausedAtMs = nowMs;
  return true;
}

// Unfreezes the session clock, shifting start and deadline forward by the
// frozen duration. Safe to call when not paused (no-op).
function resumeSession(nowMs) {
  if (state.sessionPausedAtMs === null) return false;
  const pausedForMs = Math.max(0, nowMs - state.sessionPausedAtMs);
  state.sessionPausedAtMs = null;
  if (state.sessionStartedAtMs !== null) {
    state.sessionStartedAtMs += pausedForMs;
    if (state.sessionDeadlineMs !== null) state.sessionDeadlineMs += pausedForMs;
  }
  return true;
}

Object.assign(module.exports, {
  sessionState, wrongSetSession, closeActiveSet, resetSession, pauseSession, resumeSession,
});
