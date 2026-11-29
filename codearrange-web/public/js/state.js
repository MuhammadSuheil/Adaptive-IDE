// State bersama aplikasi (sebelumnya variabel let di dalam app.js).
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});

  CA.state = {
    currentPuzzleId: null,
    currentPuzzleData: null, // full {id,title,type,description,lines} from the server for the attempt in progress
    puzzleList: [], // full ordered list from /api/puzzles, used to find "the next puzzle"
    playerName: '', // set once from /api/config; the player can't change it
    researchSessionId: '',
    researchStudyEnded: false,
    researchSetOpen: false,
    setSessionId: '',
    setSessionStatus: 'idle',
    puzzleLoading: false,
    submissionInProgress: false,
    startInProgress: false,
    setEndInProgress: false,
    setEndUncertain: false,
    studyEndInProgress: false,
    pendingSetEndOutcome: '',
    ratingStartMarked: false,
    ratingSaveInProgress: false,
    activePuzzleSet: '',
    availablePuzzleSets: [],
    timeLimitMinutes: null, // set once from /api/config if master_config.json contains the active set
    showTimerUI: true, // whether the timer display is shown in the UI (default true, can be toggled in master_config.json)
    puzzleSessionCache: new Map(), // caches per-puzzle DOM arrangement and state so participants can freely skip and return
    startTimeMs: null, // session start time (persists across Try Again and Next Puzzle)
    timerIntervalId: null,
    finished: false,
    sessionExpired: false, // true when the global session time limit has run out
    setCompleted: false, // true when all puzzles in the set have been solved
    isDragging: false, // true while a drag gesture is active; prevents click-to-move from firing
    finishedElapsedMs: null, // frozen elapsed time once Finish has been clicked
    finishedPerLine: null, // correctness map from the last grading result, for restoring highlights
    finishedExplanation: null, // explanation text that came back with the last grading result
    reviewMode: false, // set once from /api/config; whether this server instance asks for ratings
    pendingRatingAttemptId: null, // set while the rating dialog is open, for the attempt it's rating
    pausedAtMs: null, // timestamp when exam timer was paused by the rating dialog
  };
})();
