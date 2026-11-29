// Render tile kode, klik-pindah, dan drag-and-drop.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    availableList, solutionList,
  } = CA.dom;
  const S = CA.state;

  // ---- Tile rendering ------------------------------------------------------
  //
  // Builds the Available/Your Program tiles from a puzzle's line data plus
  // two explicit id-orderings -- one per list. A fresh attempt passes the
  // server's shuffled order for "available" and an empty "solution"; a
  // resumed attempt passes back whatever arrangement was saved. Either way
  // the actual DOM-building logic (and therefore tag/indentation handling)
  // is identical, so the two cases can never visually drift apart.

  function renderTiles(lines, availableOrder, solutionOrder) {
    const lineById = new Map(lines.map((line) => [line.id, line]));
    availableList.innerHTML = '';
    solutionList.innerHTML = '';
    for (const id of availableOrder) {
      const line = lineById.get(id);
      if (line) availableList.appendChild(createLineElement(line));
    }
    for (const id of solutionOrder) {
      const line = lineById.get(id);
      if (line) solutionList.appendChild(createLineElement(line));
    }
  }

  function createLineElement(line) {
    const li = document.createElement('li');

    const codeSpan = document.createElement('span');
    codeSpan.className = 'code-text';
    codeSpan.textContent = stripLeadingWhitespace(line.code);
    li.appendChild(codeSpan);

    // The server tags lines that would otherwise look identical once
    // indentation is stripped (see computeDisambiguationTags in server/puzzles.js).
    // The number reflects that line's real relative order among its
    // look-alikes, so it's something to reason about, not just a random label.
    if (line.tag !== null && line.tag !== undefined) {
      const tagSpan = document.createElement('span');
      tagSpan.className = 'line-tag';
      tagSpan.textContent = `#${line.tag}`;
      li.appendChild(tagSpan);
    }

    li.dataset.id = String(line.id);
    li.dataset.code = line.code; // full original text, indentation included; revealed after Finish
    li.draggable = true;
    li.addEventListener('dragstart', onDragStart);
    li.addEventListener('dragend', onDragEnd);

    // ---- Click-to-move -------------------------------------------------------
    // Clicking a tile moves it to the opposite list (available ↔ solution)
    // in one tap, without needing to drag. Only active when the puzzle is
    // in progress; ignored if a drag gesture is happening (isDragging guard
    // prevents this from firing at the end of a drag on touch devices).
    li.addEventListener('click', () => {
      if (S.finished || S.sessionExpired || S.isDragging || S.setEndInProgress || S.setEndUncertain || S.puzzleLoading || S.submissionInProgress) return;
      const isInAvailable = li.parentElement === availableList;
      const target = isInAvailable ? solutionList : availableList;
      target.appendChild(li);
      // Brief animation so the tile's arrival is noticed
      li.classList.remove('tile-moving');
      // Force reflow to restart animation even if already present
      void li.offsetWidth;
      li.classList.add('tile-moving');
      li.addEventListener('animationend', () => li.classList.remove('tile-moving'), { once: true });
      CA.saveState();
    });

    return li;
  }

  // Leading indentation is a strong hint about a line's nesting/position,
  // so it's hidden while the puzzle is in progress and only shown once the
  // learner clicks Finish. Only leading whitespace is stripped -- spacing
  // in the middle of a line (e.g. around operators) is left untouched.
  function stripLeadingWhitespace(code) {
    return code.replace(/^[ \t]+/, '');
  }

  function revealIndentation() {
    for (const li of [...availableList.children, ...solutionList.children]) {
      li.textContent = li.dataset.code; // drops the disambiguation tag too; no longer needed once revealed
    }
  }

  // ---- Drag and drop --------------------------------------------------------
  //
  // On every "dragover" we work out where the dragged <li> should land and
  // physically move it there immediately (a standard, well-tested vanilla-JS
  // pattern). By the time "drop" fires the element is already in place, so
  // drop just has to clean up styling.
  //
  // The dragged element is found live via `.dragging` on the DOM, not stored
  // in separate per-list JS state, so moving a line between the two lists
  // works exactly the same way as reordering within one of them.

  function onDragStart(e) {
    if (S.finished || S.sessionExpired || S.setEndInProgress || S.setEndUncertain || S.puzzleLoading || S.submissionInProgress) {
      e.preventDefault();
      return;
    }
    S.isDragging = true;
    e.target.classList.add('dragging');
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', e.target.dataset.id);
  }

  function onDragEnd(e) {
    S.isDragging = false;
    e.target.classList.remove('dragging');
    availableList.classList.remove('drag-over');
    solutionList.classList.remove('drag-over');
    // dragend always fires, whether the drag ended in a valid drop or was
    // cancelled -- and since dragover already physically relocates the
    // tile live as the drag happens, the DOM is already in its final,
    // settled arrangement by this point either way. So this is the one
    // reliable place to persist the arrangement after any drag gesture.
    CA.saveState();
  }

  function getDragAfterElement(container, y) {
    const items = [...container.querySelectorAll('li:not(.dragging)')];
    return items.reduce(
      (closest, child) => {
        const box = child.getBoundingClientRect();
        const offset = y - box.top - box.height / 2;
        if (offset < 0 && offset > closest.offset) {
          return { offset, element: child };
        }
        return closest;
      },
      { offset: Number.NEGATIVE_INFINITY, element: null }
    ).element;
  }

  function setupDropZone(container) {
    container.addEventListener('dragover', (e) => {
      if (S.setEndInProgress || S.setEndUncertain || S.puzzleLoading || S.submissionInProgress) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = 'move';
      container.classList.add('drag-over');

      const dragging = document.querySelector('.dragging');
      if (!dragging) return;

      const afterElement = getDragAfterElement(container, e.clientY);
      if (afterElement == null) {
        container.appendChild(dragging);
      } else {
        container.insertBefore(dragging, afterElement);
      }
    });

    container.addEventListener('dragleave', (e) => {
      if (e.target === container) {
        container.classList.remove('drag-over');
      }
    });

    container.addEventListener('drop', (e) => {
      e.preventDefault();
      container.classList.remove('drag-over');
      // The dragged element was already moved into place during dragover.
    });
  }

  setupDropZone(availableList);
  setupDropZone(solutionList);

  Object.assign(CA, {
    renderTiles, revealIndentation,
  });
})();
