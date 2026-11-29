// State bersama server (sebelumnya variabel let di server.js).
'use strict';

const crypto = require('crypto');
const {
  PUZZLES_DIR, CLI_PUZZLE_SET_KEY,
} = require('./config');

module.exports = {

  // The command-line set is the initial set only. The browser may switch to
  // another direct child of puzzles/ through /api/session/select-set.
  activePuzzleSetKey: CLI_PUZZLE_SET_KEY,
  activePuzzlesDir: PUZZLES_DIR,

  linkedResearchSessionId: '',
  researchSetOpen: false,
  researchStudyEnded: false,

  // ---- Session timer state ----------------------------------------------
  //
  // sessionStartedAtMs / sessionDeadlineMs drive the global exam time limit.
  // sessionPausedAtMs is set only while the review-mode rating dialog is
  // open: the clock is frozen then, and on resume both the start and the
  // deadline are shifted forward by exactly how long it was frozen, so time
  // spent rating never counts against the exam.
  sessionStartedAtMs: null,
  sessionDeadlineMs: null,
  sessionPausedAtMs: null,
  setSessionId: crypto.randomUUID(),
  setSessionStatus: 'idle',
  pendingReviewAttemptId: null,
  endedSetSessions: new Map(),
};
