// Log percobaan CSV: lock antarproses, utilitas CSV, upgrade format lama, tulis attempt dan rating.
'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {
  LOG_DIR, LOG_FILE, LOG_LOCK_FILE, LOG_BACKUP_DIR,
} = require('./config');
const state = require('./state');
const researchEvents = require('./research-events');

function getActiveLogFiles() {
  const sanitizedSetName = (state.activePuzzleSetKey === '.' ? 'root' : state.activePuzzleSetKey || 'default').replace(/[\\/:*?"<>|]/g, '_');
  const setLogFile = path.join(LOG_DIR, `${sanitizedSetName}.csv`);
  // The files an attempt is written to / a rating is updated in. De-duplicated
  // in case the active set's log name happens to collide with attempts.csv.
  return [...new Set([LOG_FILE, setLogFile])];
}

const LOG_COLUMNS = [
  'timestamp',
  'attempt_id',
  'name',
  'puzzle_set',
  'puzzle_id',
  'puzzle_title',
  'time_seconds',
  'submission_type',
  'correct',
  'correct_lines',
  'total_lines',
  'score_percent',
  'rating',
  'session_id',
];
const LOG_HEADER = LOG_COLUMNS.join(',') + '\n';
// The header written by versions of this server from before attempt_id and
// rating existed. Files with exactly this header get upgraded in place.
const LEGACY_LOG_HEADER =
  'timestamp,name,puzzle_set,puzzle_id,puzzle_title,time_seconds,submission_type,correct,correct_lines,total_lines,score_percent';
const PREVIOUS_LOG_HEADER = [
  'timestamp', 'attempt_id', 'name', 'puzzle_set', 'puzzle_id', 'puzzle_title',
  'time_seconds', 'submission_type', 'correct', 'correct_lines', 'total_lines',
  'score_percent', 'rating',
].join(',');

// ---- Cross-process locking for the shared log files -------------------
//
// The log files can be shared by several server.js processes at once -- e.g.
// one instance per student, all pointed at the same project directory. A
// single process is safe on its own: every fs call here is synchronous, and
// Node is single-threaded. But nothing stops two SEPARATE processes from
// touching the files at the same instant, and these operations are
// genuinely unsafe if that happens:
//   - creating a file with its header (a check-then-write race)
//   - upgrading a legacy file's header
//   - updateAttemptRating's read-the-whole-file-then-write-it-back cycle,
//     where one process's rewrite can silently clobber a row another
//     process appended (or re-rated) in between
// So every operation that touches a log file runs under one lock.
//
// The lock is a plain file created with the 'wx' flag, which fails with
// EEXIST if the file already exists -- an atomic create-if-absent usable as
// a cross-process mutex without any dependency. A lock older than
// LOCK_STALE_MS is assumed to belong to a crashed process and is stolen
// rather than waited on forever.

const LOCK_STALE_MS = 8000;
const LOCK_TIMEOUT_MS = 5000;
const LOCK_RETRY_MS = 20;

function acquireLogLock() {
  const start = Date.now();
  while (true) {
    try {
      const fd = fs.openSync(LOG_LOCK_FILE, 'wx');
      fs.writeSync(fd, String(process.pid));
      fs.closeSync(fd);
      return;
    } catch (err) {
      if (err.code !== 'EEXIST') throw err;
      try {
        if (Date.now() - fs.statSync(LOG_LOCK_FILE).mtimeMs > LOCK_STALE_MS) {
          fs.unlinkSync(LOG_LOCK_FILE); // previous holder likely crashed while holding it; steal it
          continue;
        }
      } catch (statErr) {
        continue; // lock file vanished between our open() and stat() -- just retry
      }
      if (Date.now() - start > LOCK_TIMEOUT_MS) {
        throw new Error(`Timed out waiting for the attempt log lock (held for over ${LOCK_TIMEOUT_MS}ms)`);
      }
      // A brief, genuinely synchronous sleep -- setTimeout can't be awaited
      // here without turning every caller async, and contention is expected
      // to be rare and measured in milliseconds.
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, LOCK_RETRY_MS);
    }
  }
}

function releaseLogLock() {
  try {
    fs.unlinkSync(LOG_LOCK_FILE);
  } catch (err) {
    // Already gone (e.g. stolen as stale by another process) -- fine.
  }
}

// Runs fn() with the log lock held, guaranteeing it can't interleave with
// any other process's log operation.
function withLogLock(fn) {
  acquireLogLock();
  try {
    return fn();
  } finally {
    releaseLogLock();
  }
}

function csvField(value) {
  const str = String(value);
  if (/[",\n]/.test(str)) {
    return '"' + str.replace(/"/g, '""') + '"';
  }
  return str;
}

function csvRow(values) {
  return values.map(csvField).join(',') + '\n';
}

// Parses one CSV line back into raw field values, respecting the quoting
// csvField() produces (quoted fields, doubled "" for an embedded quote).
// Needed to reliably find a specific row by attempt_id later, since a plain
// split(',') would break on any field -- like a puzzle title -- that
// contains a comma and is therefore quoted.
function parseCsvLine(line) {
  const fields = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (inQuotes) {
      if (c === '"') {
        if (line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        current += c;
      }
    } else if (c === '"') {
      inQuotes = true;
    } else if (c === ',') {
      fields.push(current);
      current = '';
    } else {
      current += c;
    }
  }
  fields.push(current);
  return fields;
}

// Upgrades legacy attempt logs and adds the study session column to the
// previous current format. Legacy IDs remain deterministic across master/set
// logs. A copy of the original is kept before migration. Must run under lock.
function upgradeLegacyLogFile(filePath) {
  const content = fs.readFileSync(filePath, 'utf8');
  const lines = content.split(/\r?\n/);
  if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  if (lines.length === 0) return false;
  const header = lines[0].trim();
  const isLegacy = header === LEGACY_LOG_HEADER;
  const isPrevious = header === PREVIOUS_LOG_HEADER;
  if (!isLegacy && !isPrevious) return false;

  fs.mkdirSync(LOG_BACKUP_DIR, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  fs.copyFileSync(filePath, path.join(LOG_BACKUP_DIR, `${path.basename(filePath, '.csv')}.${stamp}.pre-migration.csv`));

  const out = [LOG_COLUMNS.join(',')];
  for (let i = 1; i < lines.length; i++) {
    if (lines[i].trim() === '') continue;
    const f = parseCsvLine(lines[i]);
    if (isPrevious && f.length === 13) {
      out.push(csvRow([...f, '']).trimEnd());
      continue;
    }
    if (!isLegacy || f.length !== 11) {
      out.push(lines[i]); // unexpected shape: leave untouched rather than guess
      continue;
    }
    const h = crypto.createHash('sha1').update(lines[i]).digest('hex');
    const legacyId = `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20, 32)}`;
    out.push(csvRow([f[0], legacyId, ...f.slice(1), '-', '']).trimEnd());
  }
  fs.writeFileSync(filePath, out.join('\n') + '\n');
  return true;
}

// Makes sure filePath exists with the current header, upgrading known older
// versions first. Throws if it has some other unknown header,
// so rows are never appended to a file whose columns they don't match.
// Must run under the lock.
function ensureLogFile(filePath) {
  if (!fs.existsSync(filePath)) {
    fs.writeFileSync(filePath, LOG_HEADER);
    return;
  }
  const firstLine = fs.readFileSync(filePath, 'utf8').split(/\r?\n/)[0].trim();
  if (firstLine === '') {
    // An empty file (e.g. just created and never written to): start it properly.
    fs.writeFileSync(filePath, LOG_HEADER);
    return;
  }
  if (firstLine === LOG_COLUMNS.join(',')) return;
  if (firstLine === LEGACY_LOG_HEADER || firstLine === PREVIOUS_LOG_HEADER) {
    upgradeLegacyLogFile(filePath);
    return;
  }
  throw new Error(`Unrecognised log header in ${filePath}; refusing to append to it.`);
}

// At startup, upgrade every legacy-format CSV in logs/ (including set logs
// for sets this instance isn't serving), so the whole folder is consistent.
function upgradeAllLegacyLogs() {
  withLogLock(() => {
    for (const f of fs.readdirSync(LOG_DIR)) {
      if (!f.endsWith('.csv')) continue;
      const full = path.join(LOG_DIR, f);
      if (!fs.statSync(full).isFile()) continue;
      try {
        if (upgradeLegacyLogFile(full)) console.log(`  Upgraded legacy log to the new format: logs/${f}`);
      } catch (err) {
        console.error(`Could not upgrade logs/${f}:`, err);
      }
    }
  });
}

// Logs an attempt immediately, with rating defaulted to "-". This always
// happens at Finish/timeout regardless of review mode, so every attempt is
// guaranteed exactly one row in each log -- a rating given later (see
// updateAttemptRating) just enriches those same rows rather than being a
// separate write. Returns the attempt's id so the caller can hand it back to
// the client for that enrichment step.
function logAttempt({ name, puzzleSet, puzzleId, puzzleTitle, timeSeconds, submissionType,
  correct, correctPositions, total, timestampMs = Date.now() }) {
  return withLogLock(() => {
    const scorePercent = total > 0 ? ((correctPositions / total) * 100).toFixed(1) : '0.0';
    const attemptId = crypto.randomUUID();
    const row = csvRow([
      new Date(timestampMs).toISOString(),
      attemptId,
      name,
      puzzleSet,
      puzzleId,
      puzzleTitle,
      timeSeconds.toFixed(2),
      submissionType || 'manual',
      correct ? 'true' : 'false',
      correctPositions,
      total,
      scorePercent,
      '-',
      state.linkedResearchSessionId,
    ]);
    // Write the identical row to both the master attempts log and the set-specific log
    for (const file of getActiveLogFiles()) {
      ensureLogFile(file);
      fs.appendFileSync(file, row);
    }
    if (state.linkedResearchSessionId) {
      try {
        researchEvents.writeResearchEvent({
          eventType: 'attempt_submitted', eventTimeMs: timestampMs, puzzleSet, puzzleId,
          puzzleTitle, submissionType, outcome: correct ? 'correct' : 'incorrect', attemptId,
        });
      } catch (error) {
        console.error('Failed to write research attempt event:', error.message);
      }
    }
    return attemptId;
  });
}

// Finds the row with this attempt_id in each active log file and rewrites
// its rating field in place; every other row is left byte-for-byte as it
// was. Returns false (and changes nothing) if the id isn't found in any
// file -- e.g. a log file was rotated or edited between Finish and the
// player submitting a rating.
function updateAttemptRating(attemptId, rating) {
  return withLogLock(() => {
    let updatedAny = false;
    for (const file of getActiveLogFiles()) {
      if (!fs.existsSync(file)) continue;
      const content = fs.readFileSync(file, 'utf8');
      const lines = content.split('\n');
      if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop(); // trailing newline artifact
      if (lines.length < 2) continue;

      const header = parseCsvLine(lines[0].replace(/\r$/, ''));
      const idIndex = header.indexOf('attempt_id');
      const ratingIndex = header.indexOf('rating');
      if (idIndex === -1 || ratingIndex === -1) continue;

      for (let i = 1; i < lines.length; i++) {
        const fields = parseCsvLine(lines[i].replace(/\r$/, ''));
        if (fields[idIndex] === attemptId) {
          fields[ratingIndex] = String(rating);
          lines[i] = csvRow(fields).trimEnd();
          fs.writeFileSync(file, lines.join('\n') + '\n');
          updatedAny = true;
          break;
        }
      }
    }
    return updatedAny;
  });
}

Object.assign(module.exports, {
  csvRow, upgradeAllLegacyLogs, logAttempt, updateAttemptRating,
});
