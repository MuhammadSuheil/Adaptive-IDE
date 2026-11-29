'use strict';

// Entry point CodeArrange. Modul server ada di folder server/.
// node server.js <player-name> <puzzle-set-subfolder> [--review] (lihat server/config.js)

// config dimuat paling awal: argumen CLI divalidasi sebelum modul lain berjalan.
const { PORT, PLAYER_NAME, REVIEW_MODE } = require('./server/config');
const http = require('http');
const state = require('./server/state');
const attemptLog = require('./server/attempt-log');
const { handleRequest } = require('./server/router');

try {
  attemptLog.upgradeAllLegacyLogs();
} catch (err) {
  console.error('Legacy log upgrade skipped:', err);
}

const server = http.createServer(handleRequest);

server.listen(PORT, () => {
  console.log(`Code Arrange running at http://localhost:${PORT}`);
  console.log(`  Player:      ${PLAYER_NAME}`);
  console.log(`  Initial puzzle set: ${state.activePuzzleSetKey} (${state.activePuzzlesDir})`);
  console.log(`  Review mode: ${REVIEW_MODE ? 'on' : 'off'}`);
});
