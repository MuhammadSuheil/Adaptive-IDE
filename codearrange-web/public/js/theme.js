// Mode terang/gelap.
(() => {
  'use strict';

  const CA = (window.CodeArrange = window.CodeArrange || {});
  const {
    themeToggle, themeToggleIcon, themeToggleLabel,
  } = CA.dom;

  const THEME_STORAGE_KEY = 'codeArrange:theme';

  function normalizeTheme(theme) {
    return theme === 'dark' ? 'dark' : 'light';
  }

  function readSavedTheme() {
    try {
      return normalizeTheme(localStorage.getItem(THEME_STORAGE_KEY));
    } catch (e) {
      return 'light';
    }
  }

  function applyTheme(theme) {
    const normalizedTheme = normalizeTheme(theme);
    const isDark = normalizedTheme === 'dark';
    document.documentElement.dataset.theme = normalizedTheme;
    themeToggleIcon.textContent = isDark ? '☀' : '☾';
    themeToggleLabel.textContent = isDark ? 'Mode Terang' : 'Mode Gelap';
    themeToggle.setAttribute('aria-pressed', String(isDark));
    themeToggle.setAttribute('aria-label', isDark ? 'Aktifkan mode terang' : 'Aktifkan mode gelap');
    themeToggle.title = isDark ? 'Aktifkan mode terang' : 'Aktifkan mode gelap';
  }

  let currentTheme = readSavedTheme();
  applyTheme(currentTheme);

  themeToggle.addEventListener('click', () => {
    currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
    applyTheme(currentTheme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, currentTheme);
    } catch (e) {
      // The theme still applies for this page even when storage is unavailable.
    }
  });
})();
