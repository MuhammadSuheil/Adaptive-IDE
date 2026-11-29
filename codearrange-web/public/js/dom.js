// Referensi elemen DOM yang dipakai seluruh modul.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});

  // ---- Start screen elements ----
  const startScreen = document.getElementById('start-screen');
  const playerNameDisplay = document.getElementById('player-name-display');
  const setSelect = document.getElementById('set-select');
  const startBtn = document.getElementById('start-btn');
  const startError = document.getElementById('start-error');
  const retryResearchEndBtn = document.getElementById('retry-research-end');
  const researchSessionInput = document.getElementById('research-session-id');
  const researchSessionLinkBtn = document.getElementById('research-session-link');
  const researchSessionStatus = document.getElementById('research-session-status');
  const endStudyStartBtn = document.getElementById('end-study-start-btn');
  const endStudyPuzzleBtn = document.getElementById('end-study-puzzle-btn');
  const setSessionFeedback = document.getElementById('set-session-feedback');
  const themeToggle = document.getElementById('theme-toggle');
  const themeToggleIcon = document.getElementById('theme-toggle-icon');
  const themeToggleLabel = document.getElementById('theme-toggle-label');

  // ---- Puzzle screen elements ----
  const puzzleScreen = document.getElementById('puzzle-screen');
  const activePlayerLabel = document.getElementById('active-player');
  const activePuzzleTypeLabel = document.getElementById('active-puzzle-type');
  const activePuzzleModeLabel = document.getElementById('active-puzzle-mode');
  const timerLabel = document.getElementById('timer');
  const descriptionContent = document.getElementById('description-content');
  const modeHint = document.getElementById('mode-hint');
  const availableList = document.getElementById('available-list');
  const solutionList = document.getElementById('solution-list');
  const finishBtn = document.getElementById('finish-btn');
  const tryAgainBtn = document.getElementById('try-again-btn');
  const prevPuzzleBtn = document.getElementById('prev-puzzle-btn');
  const nextPuzzleBtn = document.getElementById('next-puzzle-btn');
  const feedback = document.getElementById('feedback');
  const explanationBox = document.getElementById('explanation-box');
  const explanationContent = document.getElementById('explanation-content');
  const ratingModal = document.getElementById('rating-modal');
  const ratingFeedback = document.getElementById('rating-feedback');
  const ratingButtons = document.getElementById('rating-buttons');

  CA.dom = {
    startScreen, playerNameDisplay, setSelect, startBtn, startError, retryResearchEndBtn,
    researchSessionInput, researchSessionLinkBtn, researchSessionStatus, endStudyStartBtn,
    endStudyPuzzleBtn, setSessionFeedback, themeToggle, themeToggleIcon, themeToggleLabel,
    puzzleScreen, activePlayerLabel, activePuzzleTypeLabel, activePuzzleModeLabel, timerLabel,
    descriptionContent, modeHint, availableList, solutionList, finishBtn, tryAgainBtn,
    prevPuzzleBtn, nextPuzzleBtn, feedback, explanationBox, explanationContent, ratingModal,
    ratingFeedback, ratingButtons,
  };
})();
