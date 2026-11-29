// Penilaian jawaban terhadap solusi yang diterima.
'use strict';


function gradeAgainst(expected, current) {
  const perLine = {};
  let correctPositions = 0;
  const checkLength = Math.min(current.length, expected.length);
  for (let i = 0; i < checkLength; i++) {
    const isCorrect = current[i] === expected[i];
    perLine[current[i]] = isCorrect;
    if (isCorrect) correctPositions++;
  }
  for (let i = checkLength; i < current.length; i++) {
    perLine[current[i]] = false;
  }

  const isFullyCorrect = current.length === expected.length && current.every((id, i) => id === expected[i]);

  return {
    correct: isFullyCorrect,
    correctPositions,
    total: expected.length,
    submittedCount: current.length,
    perLine,
  };
}

// A puzzle may accept more than one correct ordering (puzzle.solutions is
// an array of arrays). The submission only needs to match ONE of them. When
// there's no exact match, we still show the learner feedback based on
// whichever accepted solution they came closest to, so partial-credit
// messaging stays meaningful instead of just picking the first one.
function gradeSubmission(puzzle, order) {
  const current = Array.isArray(order) ? order.map(Number).filter((n) => Number.isFinite(n)) : [];
  const solutions = puzzle.solutions.length > 0 ? puzzle.solutions : [[]];

  let chosen = null;
  for (const expected of solutions) {
    const result = gradeAgainst(expected, current);
    if (result.correct) {
      chosen = result; // exact match against at least one accepted solution
      break;
    }
    if (!chosen || result.correctPositions > chosen.correctPositions) {
      chosen = result;
    }
  }

  // Lines the player used that appear in NO accepted solution -- i.e.
  // distractors. In a debug puzzle these are the plausible-but-buggy tiles,
  // so telling the player how many they used makes a wrong attempt
  // informative ("you kept a buggy line") rather than just "some lines are
  // in the wrong place".
  const acceptedIds = new Set(solutions.flat());
  chosen.wrongLines = current.filter((id) => !acceptedIds.has(id)).length;

  // An optional write-up of what the puzzle was really testing (e.g. what
  // the bug was). It only ever leaves the server here, in the grading
  // response, so it can't be read out of the puzzle payload beforehand.
  chosen.explanation = typeof puzzle.explanation === 'string' && puzzle.explanation.trim() !== '' ? puzzle.explanation : null;

  return chosen;
}

Object.assign(module.exports, {
  gradeSubmission,
});
