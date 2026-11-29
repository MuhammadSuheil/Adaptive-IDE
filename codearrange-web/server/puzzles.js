// Memuat soal dan set soal, konfigurasi set, serta menyiapkan soal untuk klien.
'use strict';

const fs = require('fs');
const path = require('path');
const {
  PUZZLES_ROOT,
} = require('./config');
const state = require('./state');

// ---- Puzzle loading -------------------------------------------------------
//
// Puzzles are read fresh on every request (there are only ever a handful of
// small JSON files, so this costs nothing) which means you can add or edit
// files in puzzles/ without restarting the server.

function loadAllPuzzles(puzzlesDir = state.activePuzzlesDir) {
  const files = fs
    .readdirSync(puzzlesDir)
    .filter((f) => f.endsWith('.json') && f !== 'master_config.json')
    .sort();
  return files.map((f) => normalizePuzzle(JSON.parse(fs.readFileSync(path.join(puzzlesDir, f), 'utf8'))));
}

function readMasterConfig() {
  const masterConfigPath = path.join(PUZZLES_ROOT, 'master_config.json');
  if (!fs.existsSync(masterConfigPath)) return {};
  try {
    return JSON.parse(fs.readFileSync(masterConfigPath, 'utf8'));
  } catch (e) {
    console.error('Failed to parse master_config.json:', e);
    return {};
  }
}

function loadActiveSetConfig(setKey = state.activePuzzleSetKey) {
  const masterConfig = readMasterConfig();
  const globalConfig = (typeof masterConfig.global === 'object' && masterConfig.global !== null) ? masterConfig.global : {};
  const setConfig = (typeof masterConfig[setKey] === 'object' && masterConfig[setKey] !== null) ? masterConfig[setKey] : {};
  const merged = { ...globalConfig, ...setConfig };
  if (merged.showTimerUI === undefined && masterConfig.showTimerUI !== undefined) {
    merged.showTimerUI = masterConfig.showTimerUI;
  }
  return merged;
}

function hasPuzzleFiles(puzzlesDir) {
  return fs.readdirSync(puzzlesDir).some((file) => file.endsWith('.json') && file !== 'master_config.json');
}

function puzzleSetLabel(setKey) {
  if (setKey === '.') return 'Root';
  return setKey
    .split(/[-_]+/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}

function discoverPuzzleSets() {
  const masterConfig = readMasterConfig();
  const configuredKeys = Object.keys(masterConfig).filter((key) => key !== 'global' && key !== 'showTimerUI');
  const available = new Map();

  for (const entry of fs.readdirSync(PUZZLES_ROOT, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const setKey = entry.name;
    const puzzlesDir = path.join(PUZZLES_ROOT, setKey);
    if (hasPuzzleFiles(puzzlesDir)) available.set(setKey, puzzlesDir);
  }

  const orderedKeys = [
    ...configuredKeys.filter((key) => available.has(key)),
    ...[...available.keys()].filter((key) => !configuredKeys.includes(key)).sort(),
  ];
  return orderedKeys.map((key) => ({
    key,
    label: puzzleSetLabel(key),
    puzzleCount: loadAllPuzzles(available.get(key)).length,
    setConfig: loadActiveSetConfig(key),
  }));
}

function resolveSelectablePuzzleSet(setKey) {
  if (typeof setKey !== 'string' || setKey.trim() === '' || setKey === '.' || setKey.includes('/') || setKey.includes('\\') || setKey === '..' || setKey.includes('..')) {
    return null;
  }
  const puzzlesDir = path.resolve(PUZZLES_ROOT, setKey);
  if (path.dirname(puzzlesDir) !== path.resolve(PUZZLES_ROOT)) return null;
  if (!fs.readdirSync(PUZZLES_ROOT).includes(setKey)) return null;
  if (!fs.existsSync(puzzlesDir) || !fs.statSync(puzzlesDir).isDirectory() || !hasPuzzleFiles(puzzlesDir)) return null;
  return { key: setKey, dir: puzzlesDir };
}

function getActiveSetTimeLimitMs() {
  const setConfig = loadActiveSetConfig();
  const timeLimitMinutes = Number(setConfig.timeLimitMinutes);
  if (!Number.isFinite(timeLimitMinutes) || timeLimitMinutes <= 0) return null;
  return timeLimitMinutes * 60 * 1000;
}

// Puzzles are authored with a "solutions" field: an array of possible
// correct orderings (each itself an array of line ids), so a puzzle can
// accept more than one valid answer. For backwards compatibility, a file
// still written with the older singular "solution": [ids] field is
// upgraded in memory to "solutions": [[ids]].
function normalizePuzzle(puzzle) {
  if (!Array.isArray(puzzle.solutions)) {
    puzzle.solutions = Array.isArray(puzzle.solution) ? [puzzle.solution] : [];
  }
  // "type" is a free-form category label (e.g. "loops", "basics") used to
  // group puzzles in the picker. Older puzzle files without one still load
  // fine -- they just land in a generic "uncategorized" group.
  if (typeof puzzle.type !== 'string' || puzzle.type.trim() === '') {
    puzzle.type = 'uncategorized';
  }
  // "mode" says what kind of task a puzzle is, and is separate from "type"
  // (the topic category) so the two can vary independently:
  //   "arrange" - rebuild the source code from its lines (the default)
  //   "output"  - the description holds code; arrange what it prints
  //   "debug"   - the description holds buggy code; rebuild the corrected
  //               version from the tiles, some of which are plausible but
  //               still buggy distractors
  // The server grades every mode identically (against "solutions", with any
  // line not in a solution counting as a distractor) -- mode only changes
  // what the UI tells the player to do.
  if (typeof puzzle.mode !== 'string' || puzzle.mode.trim() === '') {
    puzzle.mode = 'arrange';
  }
  return puzzle;
}

function findPuzzleById(id) {
  return loadAllPuzzles().find((p) => p.id === id) || null;
}

function shuffle(array) {
  const result = array.slice();
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

// Only leading whitespace is stripped for display -- spacing in the middle
// of a line (e.g. around operators) is left untouched.
function stripLeadingWhitespace(code) {
  return code.replace(/^[ \t]+/, '');
}

// Some lines become visually identical once indentation is stripped for
// display -- most commonly bare closing braces like "}". If the player has
// no way to tell those tiles apart, the puzzle would require guessing which
// physical tile the grader expects in a given slot, even for someone who
// fully understands the code. To keep it solvable, lines that collide after
// stripping get a small "#n" tag reflecting their ACTUAL relative order in
// the correct solution (#1 really does belong before #2) -- so the tag is
// checkable, not just a random label. This has to happen server-side, since
// only the server holds the solution. It only reveals relative order
// *within* a group of identical-looking lines, never each line's absolute
// position or indentation depth.
//
// The first entry in puzzle.solutions is used as the reference ordering
// (fine even when a puzzle accepts multiple solutions, since alternates are
// meant for genuinely interchangeable lines -- e.g. swapping two variable
// declarations -- which almost never share identical stripped text with
// something else). A line that isn't part of that reference solution at all
// (a pure distractor) sorts after every line that is, tie-broken by id, so
// its tag carries no positional meaning.
function computeDisambiguationTags(puzzle) {
  const referenceSolution = puzzle.solutions[0] || [];
  const positionById = new Map();
  referenceSolution.forEach((id, index) => positionById.set(id, index));

  const groupsByStrippedText = new Map();
  for (const line of puzzle.lines) {
    const stripped = stripLeadingWhitespace(line.code);
    if (!groupsByStrippedText.has(stripped)) {
      groupsByStrippedText.set(stripped, []);
    }
    groupsByStrippedText.get(stripped).push(line);
  }

  const tagById = new Map();
  for (const group of groupsByStrippedText.values()) {
    if (group.length < 2) continue; // no collision, no tag needed
    const sorted = [...group].sort((a, b) => {
      const posA = positionById.has(a.id) ? positionById.get(a.id) : Infinity;
      const posB = positionById.has(b.id) ? positionById.get(b.id) : Infinity;
      return posA !== posB ? posA - posB : a.id - b.id;
    });
    sorted.forEach((line, index) => tagById.set(line.id, index + 1));
  }
  return tagById;
}

// Strip the solutions and shuffle line order before sending a puzzle to the
// browser, so opening dev tools doesn't just hand over the answer. Each
// line also gets its disambiguation tag (see computeDisambiguationTags),
// which is the one deliberate, minimal exception to that.
function toClientPuzzle(puzzle) {
  const tagById = computeDisambiguationTags(puzzle);
  return {
    id: puzzle.id,
    title: puzzle.title,
    type: puzzle.type,
    mode: puzzle.mode,
    description: puzzle.description,
    lines: shuffle(puzzle.lines).map(({ id, code }) => ({
      id,
      code,
      tag: tagById.has(id) ? tagById.get(id) : null,
    })),
  };
}

Object.assign(module.exports, {
  loadAllPuzzles, loadActiveSetConfig, discoverPuzzleSets, resolveSelectablePuzzleSet,
  getActiveSetTimeLimitMs, findPuzzleById, toClientPuzzle,
});
