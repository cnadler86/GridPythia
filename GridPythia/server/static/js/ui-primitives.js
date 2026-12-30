// Shared Modern Web UI primitives with targeted progressive-enhancement fallbacks.
import { onLangChange, t } from './i18n.js';

// ── Responsive Navbar (measurement-based collapse) ────────────────────────
export function initNavbar(headerEl) {
  if (!headerEl) return;
  const inner = headerEl.querySelector('.header-inner');
  const menu = headerEl.querySelector('.site-menu');
  if (!inner || !menu) return;

  let lastWidth = 0;

  const measure = () => {
    const currentWidth = headerEl.getBoundingClientRect().width;
    const isCurrentlyWide = headerEl.classList.contains('is-wide');
    // While collapsed, only re-test inline layout when header grows.
    if (!isCurrentlyWide && currentWidth <= lastWidth && lastWidth > 0) return;
    lastWidth = currentWidth;

    const wasOpen = menu.matches(':popover-open, .\\:popover-open');
    headerEl.classList.add('is-measuring');
    headerEl.classList.add('is-wide');
    menu.removeAttribute('popover');

    const fits = inner.scrollWidth <= inner.clientWidth + 1;

    if (fits) {
      headerEl.classList.add('is-wide');
      menu.removeAttribute('popover');
    } else {
      headerEl.classList.remove('is-wide');
      menu.setAttribute('popover', 'auto');
      if (wasOpen && typeof menu.showPopover === 'function') {
        try {
          menu.showPopover();
        } catch {
          // ignore if unavailable
        }
      }
    }

    requestAnimationFrame(() => headerEl.classList.remove('is-measuring'));
  };

  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(measure);
    ro.observe(headerEl);
    ro.observe(menu);
  }
  window.addEventListener('resize', measure);
  onLangChange(() => {
    lastWidth = 0;
    measure();
  });
  measure();
}

// ── Native <dialog> light-dismiss fallback ────────────────────────────────
export function initDialogFallbacks(root = document) {
  if ('closedBy' in HTMLDialogElement.prototype) return;

  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };

  for (const dialog of root.querySelectorAll('dialog[closedby="any"]')) {
    if (dialog.dataset.lightDismissBound === '1') continue;
    dialog.dataset.lightDismissBound = '1';
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => {
      pressedOutside = outside(e, dialog);
    });
    dialog.addEventListener('pointerup', (e) => {
      if (pressedOutside && outside(e, dialog) && dialog.open) {
        dialog.close();
      }
      pressedOutside = false;
    });
  }
}

// ── Native <input type="checkbox" switch> fallback ────────────────────────
export function initSwitchFallbacks(root = document) {
  if ('switch' in HTMLInputElement.prototype) return;
  for (const input of root.querySelectorAll('input[type="checkbox"][switch]')) {
    input.setAttribute('role', 'switch');
    input.classList.add('switch-fallback');
  }
}

// ── Accessible Toggletips / Hint Popovers ─────────────────────────────────
const ownedExpandedTriggers = new WeakSet();
let toggletipListenersBound = false;

export function initToggletips(root = document) {
  if (!toggletipListenersBound) {
    toggletipListenersBound = true;

    // Fallback when popover="hint" is unsupported (maps to manual otherwise).
    const probe = document.createElement('div');
    probe.popover = 'hint';
    if (probe.popover !== 'hint') {
      document.addEventListener(
        'beforetoggle',
        ({ target, newState }) => {
          if (
            newState === 'open' &&
            target instanceof HTMLElement &&
            target.getAttribute('popover') === 'hint' &&
            target.id &&
            document.querySelector(`[popovertarget="${CSS.escape(target.id)}"]`)
          ) {
            target.setAttribute('popover', 'auto');
          }
        },
        true,
      );
    }

    document.addEventListener(
      'toggle',
      (ev) => {
        const target = ev.target;
        if (!(target instanceof HTMLElement) || !target.id) return;
        const isOpen = target.matches(':popover-open, .\\:popover-open');
        const sel = `[interestfor="${CSS.escape(target.id)}"], [popovertarget="${CSS.escape(target.id)}"]`;
        for (const trigger of document.querySelectorAll(sel)) {
          if (ownedExpandedTriggers.has(trigger)) {
            trigger.setAttribute('aria-expanded', String(isOpen));
          }
        }
      },
      true,
    );
  }

  for (const trigger of root.querySelectorAll('[popovertarget]')) {
    const id = trigger.getAttribute('popovertarget');
    if (!id) continue;
    const hint = document.getElementById(id);
    if (!hint || hint.getAttribute('popover') !== 'hint') continue;
    if (!hint.hasAttribute('role')) hint.setAttribute('role', 'tooltip');
    if (!trigger.hasAttribute('aria-expanded')) {
      const open = hint.matches(':popover-open, .\\:popover-open');
      trigger.setAttribute('aria-expanded', String(open));
      ownedExpandedTriggers.add(trigger);
    }
  }
}

// ── Toast Notifications (popover="manual" + ariaNotify / live region) ─────
function getAnnouncer() {
  let el = document.getElementById('live-announcer');
  if (!el) {
    el = document.createElement('div');
    el.id = 'live-announcer';
    el.className = 'visually-hidden';
    el.setAttribute('aria-live', 'polite');
    document.body.append(el);
  }
  return el;
}

export function announce(message) {
  if (typeof document.ariaNotify === 'function') {
    document.ariaNotify(message);
    return;
  }
  const el = getAnnouncer();
  el.textContent = '';
  setTimeout(() => {
    el.textContent = message;
  }, 50);
}

let toastSeq = 0;

export function showToast(message, { variant = 'ok', durationMs = 4500, persistent = false } = {}) {
  let region = document.getElementById('toast-region');
  if (!region) {
    region = document.createElement('div');
    region.id = 'toast-region';
    region.className = 'toast-region';
    region.setAttribute('role', 'region');
    region.setAttribute('aria-label', t('common.notifications'));
    document.body.append(region);
  }

  // Avoid showing toasts behind open modal dialogs.
  if (document.querySelector('dialog:modal')) {
    announce(message);
    return;
  }

  const toast = document.createElement('div');
  const id = `gp-toast-${++toastSeq}`;
  toast.id = id;
  toast.className = `toast ${variant}`;
  toast.setAttribute('popover', 'manual');

  const text = document.createElement('span');
  text.textContent = message;

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'btn btn-sm';
  closeBtn.setAttribute('popovertarget', id);
  closeBtn.setAttribute('popovertargetaction', 'hide');
  closeBtn.setAttribute('aria-label', t('common.close'));
  closeBtn.textContent = '×';

  toast.append(text, closeBtn);
  region.append(toast);

  if (typeof toast.showPopover === 'function') {
    try {
      toast.showPopover();
    } catch {
      toast.hidden = false;
    }
  }

  announce(message);

  let timer = null;
  const dismiss = () => {
    clearTimeout(timer);
    if (document.activeElement && toast.contains(document.activeElement)) {
      const next = toast.nextElementSibling || toast.previousElementSibling;
      next?.querySelector('button')?.focus();
    }
    if (typeof toast.hidePopover === 'function') {
      try {
        toast.hidePopover();
      } catch {
        // ignore
      }
    }
    setTimeout(() => toast.remove(), 250);
  };

  closeBtn.addEventListener('click', dismiss);

  const schedule = () => {
    if (persistent) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (toast.contains(document.activeElement)) {
        schedule();
        return;
      }
      dismiss();
    }, durationMs);
  };

  toast.addEventListener('focusin', () => clearTimeout(timer));
  toast.addEventListener('focusout', schedule);
  toast.addEventListener('pointerenter', () => clearTimeout(timer));
  toast.addEventListener('pointerleave', schedule);
  schedule();
}

// ── Validation Sync (:user-invalid ↔ aria-invalid + fallback) ─────────────
export function initValidationSync(formEl) {
  if (!formEl) return;

  const supportsUserInvalid = CSS.supports('selector(:user-invalid)');
  const supportsHas = CSS.supports('selector(:has(a))');
  const dirtyState = new WeakMap();
  const flagged = new WeakSet();
  const announced = new WeakSet();
  let announceTimer;
  let announcedField;

  const linkError = (el, shown) => {
    const errorId = el.dataset?.error;
    if (!errorId) return;
    const ids = (el.getAttribute('aria-describedby') || '')
      .split(/\s+/)
      .filter((id) => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) el.setAttribute('aria-describedby', ids.join(' '));
    else el.removeAttribute('aria-describedby');
  };

  const announceFieldError = (el) => {
    const errorId = el.dataset?.error;
    if (!errorId) return;
    const errorEl = document.getElementById(errorId);
    if (!errorEl) return;
    const labelText = el.labels?.[0]?.textContent?.trim() || el.name || '';
    const msg = errorEl.textContent?.trim() || '';
    clearTimeout(announceTimer);
    const ann = getAnnouncer();
    ann.textContent = '';
    announcedField = el;
    announceTimer = setTimeout(() => {
      ann.textContent = labelText ? `${labelText}: ${msg}` : msg;
    }, 450);
  };

  const updateParentFallback = (el) => {
    if (supportsHas) return;
    for (const sel of ['.config-section', 'details.panel']) {
      const container = el.closest(sel);
      if (container) {
        const hasErr = container.querySelector(':is(:user-invalid, .user-invalid-fallback)');
        container.classList.toggle('has-error-fallback', Boolean(hasErr));
      }
    }
  };

  const syncAria = (el, shouldAnnounce = false) => {
    if (!el.matches?.('input, select, textarea')) return;
    const invalid = supportsUserInvalid
      ? el.matches(':user-invalid')
      : el.classList.contains('user-invalid-fallback');

    if (invalid) {
      if (shouldAnnounce && !announced.has(el)) {
        announceFieldError(el);
        announced.add(el);
      }
      el.setAttribute('aria-invalid', 'true');
      linkError(el, true);
      flagged.add(el);
    } else if (flagged.has(el) || el.getAttribute('aria-invalid') !== 'true') {
      el.setAttribute('aria-invalid', 'false');
      linkError(el, false);
      flagged.delete(el);
      announced.delete(el);
      if (announcedField === el) {
        clearTimeout(announceTimer);
        getAnnouncer().textContent = '';
      }
    }
    updateParentFallback(el);
  };

  const updateFallbackState = (el) => {
    if (supportsUserInvalid || !el.checkValidity) return;
    const isValid = el.validity.valid;
    el.classList.toggle('user-invalid-fallback', !isValid);
    el.classList.toggle('user-valid-fallback', isValid);
  };

  for (const el of formEl.querySelectorAll('input, select, textarea')) {
    if (!el.hasAttribute('aria-invalid')) el.setAttribute('aria-invalid', 'false');
  }

  formEl.addEventListener(
    'blur',
    (e) => {
      const el = e.target;
      if (!el.matches?.('input, select, textarea')) return;
      if (!supportsUserInvalid) {
        const st = dirtyState.get(el) || { interacted: false, blurred: false };
        st.blurred = true;
        dirtyState.set(el, st);
        if (st.interacted) updateFallbackState(el);
      }
      syncAria(el, true);
    },
    true,
  );

  formEl.addEventListener('input', (e) => {
    const el = e.target;
    if (!el.matches?.('input, select, textarea')) return;
    if (!supportsUserInvalid) {
      const st = dirtyState.get(el) || { interacted: false, blurred: false };
      st.interacted = true;
      dirtyState.set(el, st);
      if (st.blurred) updateFallbackState(el);
    }
    if (el.hasAttribute('aria-invalid')) syncAria(el, false);
  });

  formEl.addEventListener(
    'change',
    (e) => {
      const el = e.target;
      if (!el.matches?.('input, select, textarea')) return;
      if (!supportsUserInvalid) {
        dirtyState.set(el, { interacted: true, blurred: true });
        updateFallbackState(el);
      }
      syncAria(el, true);
    },
    true,
  );

  formEl.addEventListener(
    'invalid',
    (e) => {
      const el = e.target;
      if (!supportsUserInvalid) {
        dirtyState.set(el, { interacted: true, blurred: true });
        updateFallbackState(el);
      }
      announced.add(el);
      syncAria(el, false);
    },
    true,
  );

  return { syncAll: () => formEl.querySelectorAll('input, select, textarea').forEach((el) => syncAria(el, false)) };
}
