// Two-state color-scheme toggle synchronized with <meta name="color-scheme">.
const STORAGE_KEY = 'color-scheme';
const listeners = new Set();

function getMeta() {
  return document.querySelector('meta[name="color-scheme"]');
}

function systemScheme() {
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function storedScheme() {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    return val === 'dark' || val === 'light' ? val : null;
  } catch {
    return null;
  }
}

export function getEffectiveTheme() {
  return storedScheme() ?? systemScheme();
}

function applyMetaContent(value) {
  const meta = getMeta();
  if (meta) {
    meta.content = value ?? 'light dark';
  }
}

function notify() {
  const theme = getEffectiveTheme();
  window.dispatchEvent(new CustomEvent('gp:theme-change', { detail: { theme } }));
  for (const cb of listeners) {
    try {
      cb(theme);
    } catch {
      // Keep other listeners running.
    }
  }
}

export function onThemeChange(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function initThemeToggle(buttonEl) {
  // Sync meta on load in case script ran after DOM mutation.
  applyMetaContent(storedScheme());

  if (buttonEl) {
    buttonEl.addEventListener('click', () => {
      const current = getEffectiveTheme();
      const target = current === 'dark' ? 'light' : 'dark';
      const osScheme = systemScheme();

      if (target === osScheme) {
        try {
          localStorage.removeItem(STORAGE_KEY);
        } catch {
          // Storage blocked; still update page.
        }
        applyMetaContent('light dark');
      } else {
        try {
          localStorage.setItem(STORAGE_KEY, target);
        } catch {
          // Storage blocked; still update page.
        }
        applyMetaContent(target);
      }
      notify();
    });
  }

  window.addEventListener('storage', (ev) => {
    if (ev.key === STORAGE_KEY) {
      applyMetaContent(ev.newValue === 'dark' || ev.newValue === 'light' ? ev.newValue : 'light dark');
      notify();
    }
  });

  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    // Do NOT delete stored overrides when OS changes.
    notify();
  });
}
