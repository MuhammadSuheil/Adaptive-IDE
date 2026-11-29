// Label tipe/mode soal, teks kaya (deskripsi dan penjelasan), format waktu.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    activePuzzleModeLabel, descriptionContent, modeHint, explanationBox, explanationContent,
  } = CA.dom;

  function isTimerUIVisible(val) {
    if (val === undefined || val === null) return true;
    if (typeof val === 'boolean') return val;
    if (typeof val === 'number') return val !== 0;
    if (typeof val === 'string') {
      const s = val.trim().toLowerCase();
      if (s === 'off' || s === 'false' || s === '0' || s === 'hide' || s === 'hidden') return false;
      return true;
    }
    return true;
  }

  const TYPE_LABELS = {
    basics: 'Dasar',
    variables: 'Variabel',
    loops: 'Perulangan',
    arrays: 'Array',
    string: 'String',
    strings: 'String',
    uncategorized: 'Lainnya',
  };

  function humanizeType(type) {
    if (!type) return '';
    const lower = type.toLowerCase();
    if (TYPE_LABELS[lower]) return TYPE_LABELS[lower];
    return type
      .split(/[_-]+/)
      .filter(Boolean)
      .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ');
  }

  // ---- Puzzle modes --------------------------------------------------------
  //
  // "mode" is what kind of task a puzzle is (separate from "type", its topic).
  // The default, "arrange", is the original behaviour and deliberately shows
  // no extra badge or hint, so existing puzzles look exactly as before. The
  // other modes get a badge in the header and a one-line instruction under
  // the description.

  const MODE_INFO = {
    arrange: { label: '', hint: '' },
    output: {
      label: 'Tebak Output',
      hint: 'Perhatikan apa yang dicetak oleh program pada deskripsi, lalu susun baris output sesuai urutan tampilannya.',
    },
    debug: {
      label: 'Debug & Perbaiki',
      hint:
        'Program pada deskripsi memiliki bug / kesalahan. Susun kembali versi yang benar dari potongan kode yang tersedia. ' +
        'Beberapa potongan kode terlihat benar namun masih memiliki bug, sehingga tidak semua potongan kode digunakan.',
    },
  };

  function applyMode(mode) {
    const info = MODE_INFO[mode || 'arrange'] || { label: humanizeType(mode), hint: '' };
    activePuzzleModeLabel.textContent = info.label;
    modeHint.textContent = info.hint;
    modeHint.classList.toggle('hidden', !info.hint);
  }

  function describeWrongLines(count, mode) {
    if (mode === 'debug') {
      return `${count} baris yang Anda gunakan masih mengandung bug.`;
    }
    return `${count} baris yang Anda gunakan tidak termasuk dalam solusi yang benar.`;
  }

  function showExplanation(text) {
    if (!text) {
      hideExplanation();
      return;
    }
    renderRichText(explanationContent, text);
    explanationBox.classList.remove('hidden');
  }

  function hideExplanation() {
    explanationBox.classList.add('hidden');
    explanationContent.innerHTML = '';
  }

  // ---- Description rendering ---------------------------------------------
  //
  // A puzzle's description is plain text, but may contain a fenced code
  // snippet delimited by ``` on its own, exactly like Markdown. Splitting on
  // ``` alternates between text segments (even indices) and code segments
  // (odd indices). Code segments are rendered line-by-line, each with its
  // own line number, in a monospaced block that preserves indentation
  // exactly -- rather than as a single wrapped paragraph, where the
  // browser's normal whitespace collapsing would run everything onto one
  // line and destroy the snippet's formatting.

  function renderDescription(description) {
    renderRichText(descriptionContent, description);
  }

  // Shared by the description and the post-Finish explanation, so both can
  // contain fenced code snippets that render the same line-numbered way.
  function renderRichText(container, text) {
    container.innerHTML = '';
    const segments = text.split('```');
    segments.forEach((segment, index) => {
      const isCode = index % 2 === 1;
      if (isCode) {
        const codeText = segment.replace(/^\n/, '').replace(/\n$/, '');
        if (codeText.trim() !== '') {
          container.appendChild(codeBlock(codeText));
        }
      } else if (segment.trim() !== '') {
        container.appendChild(textParagraph(segment.trim()));
      }
    });
  }

  function textParagraph(text) {
    const div = document.createElement('div');
    div.className = 'description-text-block';
    div.textContent = text;
    return div;
  }

  function codeBlock(codeText) {
    const container = document.createElement('div');
    container.className = 'description-code';
    const lines = codeText.split('\n');
    lines.forEach((lineText, i) => {
      const lineDiv = document.createElement('div');
      lineDiv.className = 'description-code-line';

      const number = document.createElement('span');
      number.className = 'description-code-line-number';
      number.textContent = String(i + 1);

      const text = document.createElement('span');
      text.className = 'description-code-line-text';
      text.textContent = lineText;

      lineDiv.appendChild(number);
      lineDiv.appendChild(text);
      container.appendChild(lineDiv);
    });
    return container;
  }

  function formatElapsed(elapsedMs) {
    const totalSeconds = Math.floor(elapsedMs / 1000);
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}:${String(seconds).padStart(2, '0')}`;
  }

  Object.assign(CA, {
    isTimerUIVisible, humanizeType, applyMode, describeWrongLines, showExplanation, hideExplanation,
    renderDescription, textParagraph, formatElapsed,
  });
})();
