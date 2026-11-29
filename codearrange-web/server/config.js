// Konfigurasi server: port, path, argumen CLI, tipe MIME, lokasi log dan sesi sensor.
'use strict';

const fs = require('fs');
const path = require('path');

// Folder project codearrange-web (satu tingkat di atas folder server/).
const ROOT = path.join(__dirname, '..');

const PORT = process.env.PORT || 3000;
const PUBLIC_DIR = path.join(ROOT, 'public');
const PUZZLES_ROOT = path.join(ROOT, 'puzzles');

// ---- Command-line arguments --------------------------------------------
//
// node server.js <player-name> <puzzle-set-subfolder> [--review]
//
// <player-name>          Locked in for the whole session -- the browser UI
//                         displays it but never lets the player change it.
// <puzzle-set-subfolder> A folder path relative to puzzles/ (use "." for
//                         puzzles/ itself). Only *.json files inside that
//                         folder are loaded; puzzles elsewhere under
//                         puzzles/ are not reachable by this server
//                         instance. This is meant for running one server
//                         per player/quiz-set, e.g.
//                         `node server.js "Alice" exam-set-a`.
// --review                Turns on review mode: after Finish, the player is
//                         asked to rate the puzzle's difficulty 1 (very
//                         easy) to 10 (very hard), and that rating is
//                         recorded in the attempt log. The exam timer is
//                         paused while the rating dialog is open. Can appear
//                         anywhere on the command line. Without it, every
//                         logged attempt's rating is "-".

const rawArgs = process.argv.slice(2);
const REVIEW_MODE = rawArgs.includes('--review');
const [cliPlayerName, cliPuzzleSubfolder] = rawArgs.filter((arg) => arg !== '--review');

if (!cliPlayerName || !cliPuzzleSubfolder) {
  console.error('Usage: node server.js <player-name> <puzzle-set-subfolder> [--review]');
  console.error('');
  console.error('  <player-name>            Name recorded in the attempt log; locked for the session.');
  console.error('  <puzzle-set-subfolder>   Folder inside puzzles/ whose *.json files will be served.');
  console.error('                           Use "." to serve puzzles/ itself.');
  console.error('  --review                 Ask the player to rate each puzzle\'s difficulty 1-10 after Finish, and');
  console.error('                           record that rating in the attempt log.');
  console.error('');
  console.error('Example: node server.js "Ada Lovelace" exam-set-a --review');
  process.exit(1);
}

const PLAYER_NAME = cliPlayerName;

const PUZZLES_DIR = path.resolve(PUZZLES_ROOT, cliPuzzleSubfolder);
const CLI_PUZZLE_SET_KEY = path.relative(PUZZLES_ROOT, PUZZLES_DIR) || '.';
const isInsidePuzzlesRoot =
  PUZZLES_DIR === PUZZLES_ROOT || PUZZLES_DIR.startsWith(PUZZLES_ROOT + path.sep);
if (!isInsidePuzzlesRoot) {
  console.error(`Puzzle set subfolder must resolve to a path inside ${PUZZLES_ROOT}`);
  console.error(`Got: ${cliPuzzleSubfolder} -> ${PUZZLES_DIR}`);
  process.exit(1);
}
if (!fs.existsSync(PUZZLES_DIR) || !fs.statSync(PUZZLES_DIR).isDirectory()) {
  console.error(`Puzzle set folder not found: ${PUZZLES_DIR}`);
  process.exit(1);
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

// ---- Attempt logging --------------------------------------------------
//
// Every time a learner clicks "Finish" (or the session time limit expires),
// the server (not the browser) grades the attempt and appends an identical
// row to BOTH logs/attempts.csv (master log) and logs/<puzzle-set>.csv.
// Doing the logging server-side, using the server's own grading result,
// means the log can't be spoofed by editing client-side JavaScript.
//
// Each row gets a server-generated attempt_id, and a rating column that is
// "-" until (in review mode) the player rates the puzzle's difficulty --
// at which point that same row is updated in place in both files.

const LOG_DIR = path.join(ROOT, 'logs');
const LOG_FILE = path.join(LOG_DIR, 'attempts.csv');
const LOG_LOCK_FILE = path.join(LOG_DIR, 'attempts.csv.lock');
const LOG_BACKUP_DIR = path.join(LOG_DIR, 'legacy-backup');
const SENSOR_SESSIONS_ROOT = path.resolve(
  process.env.CODEARRANGE_SESSIONS_ROOT || path.join(ROOT, '..', 'sessions'),
);
fs.mkdirSync(LOG_DIR, { recursive: true }); // safe to call from multiple processes at once (mkdir -p semantics)

Object.assign(module.exports, {
  PORT, PUBLIC_DIR, PUZZLES_ROOT, REVIEW_MODE, PLAYER_NAME, PUZZLES_DIR, CLI_PUZZLE_SET_KEY,
  MIME_TYPES, LOG_DIR, LOG_FILE, LOG_LOCK_FILE, LOG_BACKUP_DIR, SENSOR_SESSIONS_ROOT,
});
