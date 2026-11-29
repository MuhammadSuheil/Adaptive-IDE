// Penanda event penelitian ke folder sesi sensor.
'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {
  SENSOR_SESSIONS_ROOT,
} = require('./config');
const state = require('./state');
const puzzles = require('./puzzles');
const attemptLog = require('./attempt-log');

const RESEARCH_EVENT_COLUMNS = [
  'event_id', 'session_id', 'attempt_id', 'event_type', 'event_time_ms', 'event_time_wib',
  'server_received_at_utc', 'puzzle_set', 'difficulty_level', 'puzzle_id',
  'puzzle_title', 'submission_type', 'outcome',
];
const ALLOWED_RESEARCH_EVENTS = new Set([
  'session_linked', 'set_started', 'puzzle_started', 'attempt_submitted', 'rating_started', 'rating_ended', 'set_ended', 'study_ended',
]);

function difficultyLevelForSet(setKey) {
  if (!setKey) return '';
  const configured = puzzles.loadActiveSetConfig(setKey).difficultyLevel;
  if (['easy', 'medium', 'hard', 'practice'].includes(configured)) return configured;
  if (setKey === 'demo' || setKey.toLowerCase().startsWith('demo')) return 'practice';
  const match = setKey.toLowerCase().match(/^(easy|medium|hard)(?:[-_]|$)/);
  return match ? match[1] : '';
}

function researchSessionDirectory(sessionId) {
  if (typeof sessionId !== 'string' || !/^[A-Za-z0-9_-]{1,160}$/.test(sessionId)) return null;
  const candidate = path.resolve(SENSOR_SESSIONS_ROOT, sessionId);
  if (path.dirname(candidate) !== SENSOR_SESSIONS_ROOT) return null;
  if (!fs.existsSync(candidate) || !fs.statSync(candidate).isDirectory()) return null;
  return candidate;
}

function writeResearchEvent({ eventType, eventTimeMs = Date.now(), puzzleSet = state.activePuzzleSetKey,
  puzzleId = '', puzzleTitle = '', submissionType = '', outcome = '', attemptId = '' }) {
  if (!state.linkedResearchSessionId) return false;
  if (!ALLOWED_RESEARCH_EVENTS.has(eventType)) throw new Error('Unknown research event type.');
  const directory = researchSessionDirectory(state.linkedResearchSessionId);
  if (!directory) throw new Error('Folder sesi sensor tidak lagi tersedia.');
  const timestamp = Number(eventTimeMs);
  if (!Number.isFinite(timestamp) || timestamp <= 0) throw new Error('Waktu event tidak valid.');
  const wibTime = new Date(timestamp + 7 * 60 * 60 * 1000).toISOString().replace('Z', '+07:00');
  const row = attemptLog.csvRow([
    crypto.randomUUID(), state.linkedResearchSessionId, attemptId, eventType, Math.round(timestamp),
    wibTime,
    new Date().toISOString(), puzzleSet || '', difficultyLevelForSet(puzzleSet || state.activePuzzleSetKey),
    puzzleId, puzzleTitle, submissionType, outcome,
  ]);
  const eventPath = path.join(directory, 'task_events.csv');
  if (!fs.existsSync(eventPath)) {
    try {
      fs.writeFileSync(eventPath, RESEARCH_EVENT_COLUMNS.join(',') + '\n', { flag: 'wx' });
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    }
  }
  fs.appendFileSync(eventPath, row, 'utf8');
  return true;
}

Object.assign(module.exports, {
  researchSessionDirectory, writeResearchEvent,
});
