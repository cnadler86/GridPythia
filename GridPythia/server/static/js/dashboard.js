// GridPythia Dashboard (ES module, zero build step).
import { getEffectiveTheme, initThemeToggle, onThemeChange } from './theme.js';
import { initLangToggle, onLangChange, t } from './i18n.js';
import {
  initNavbar,
  initSwitchFallbacks,
  initToggletips,
  showToast,
} from './ui-primitives.js';

let TZ = 'UTC';
let CFG = null;
let TABS = [];
let ACTIVE_TAB_ID = null;
let LAST_OPT = null;
let CHART_DATA = {};
let HAS_ANY_CHART = false;
let PRED_CHART_SCOPE = null;
let OPT_CHART_SCOPE = null;
let BUSY = false;
let WS = null;
let WS_RETRY_MS = 1000;
let BACKEND_POLL_TIMER = null;
let SCHEDULER_RUN_AT_MS = null;
let MQTT_STATE = { enabled: false, connected: false };
let APPLIANCE_FORECASTS = [];
const INVERTER_CACHE = {};

const MODE_META = {
  0: { icon: '⏸', key: 'mode.0' },
  1: { icon: '↓', key: 'mode.1' },
  2: { icon: '↓', key: 'mode.2' },
  3: { icon: '↑', key: 'mode.3' },
  4: { icon: '↑', key: 'mode.4' },
};

const TAB_LABEL_KEYS = {
  'tab-elecprice': 'tab.elecprice',
  'tab-feedin': 'tab.feedin',
  'tab-load': 'tab.load',
  'tab-pv': 'tab.pv',
  'tab-weather': 'tab.weather',
};

// ── Formatting & API helpers ──────────────────────────────────────────────
function fmtAge(s) {
  if (s == null) return '—';
  if (s < 60) return t('dash.age_s', { n: Math.round(s) });
  if (s < 3600) return t('dash.age_m', { n: Math.round(s / 60) });
  return t('dash.age_h', { n: Math.round(s / 3600) });
}

function fmtTimestamp(isoStr) {
  if (!isoStr) return '—';
  try {
    return new Date(isoStr).toLocaleString(undefined, {
      timeZone: TZ,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return isoStr;
  }
}

function fmtShortTime(isoStr) {
  if (!isoStr) return '—';
  try {
    return new Date(isoStr).toLocaleString(undefined, {
      timeZone: TZ,
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return isoStr;
  }
}

function setSpinner(on) {
  const el = document.getElementById('spinner-global');
  if (el) el.hidden = !on;
}

function setActionStatus(msg, variant = '') {
  const el = document.getElementById('action-status');
  if (!el) return;
  el.textContent = msg;
  el.style.color =
    variant === 'ok'
      ? 'var(--ok)'
      : variant === 'warn'
        ? 'var(--warn)'
        : variant === 'err'
          ? 'var(--err)'
          : 'var(--text-muted)';
}

async function apiFetch(path, method = 'GET', body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  if (r.status === 204) return null;
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail || r.statusText);
  }
  return r.json();
}

// ── Plotly dynamic theme adapter ──────────────────────────────────────────
let plotlyWaitPromise = null;

function waitForPlotly(timeoutMs = 8000) {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (plotlyWaitPromise) return plotlyWaitPromise;
  plotlyWaitPromise = new Promise((resolve, reject) => {
    const start = Date.now();
    const check = () => {
      if (window.Plotly) {
        resolve(window.Plotly);
        return;
      }
      if (Date.now() - start >= timeoutMs) {
        plotlyWaitPromise = null;
        reject(new Error('Plotly library could not be loaded.'));
        return;
      }
      setTimeout(check, 100);
    };
    check();
  });
  return plotlyWaitPromise;
}

function applyPlotlyTheme(fig) {
  const isDark = getEffectiveTheme() === 'dark';
  const paperBg = 'rgba(0,0,0,0)';
  const plotBg = isDark ? '#121721' : '#ffffff';
  const fontColor = isDark ? '#e2e8f5' : '#1c2230';
  const gridColor = isDark ? '#2a3345' : '#e5e9f0';
  const minorGridColor = isDark ? 'rgba(148,163,184,0.14)' : 'rgba(100,116,139,0.18)';
  const legendBg = isDark ? 'rgba(22,27,36,0.85)' : 'rgba(255,255,255,0.85)';
  const legendBorder = isDark ? '#3a465c' : '#cbd5e1';

  const layout = structuredClone(fig.layout || {});
  layout.paper_bgcolor = paperBg;
  layout.plot_bgcolor = plotBg;
  layout.font = { ...(layout.font || {}), color: fontColor };
  layout.hoverlabel = {
    ...(layout.hoverlabel || {}),
    bgcolor: isDark ? '#1f2736' : '#ffffff',
    bordercolor: legendBorder,
    font: { ...(layout.hoverlabel?.font || {}), color: fontColor },
  };
  if (Array.isArray(layout.annotations)) {
    layout.annotations = layout.annotations.map((ann) => ({
      ...ann,
      font: { ...(ann?.font || {}), color: fontColor },
    }));
  }
  layout.autosize = true;

  for (const key of Object.keys(layout)) {
    if (key.startsWith('xaxis') || key.startsWith('yaxis')) {
      const axis = { ...(layout[key] || {}) };
      axis.gridcolor = gridColor;
      axis.zerolinecolor = isDark ? '#42506b' : '#cbd5e1';
      axis.linecolor = gridColor;
      if (axis.minor) {
        axis.minor = { ...axis.minor, gridcolor: minorGridColor };
      }
      layout[key] = axis;
    } else if (key.startsWith('legend')) {
      layout[key] = {
        ...(layout[key] || {}),
        bgcolor: legendBg,
        bordercolor: legendBorder,
        font: { ...(layout[key]?.font || {}), color: fontColor },
      };
    }
  }

  return { data: fig.data || [], layout };
}

// ── Ticker (clock, countdown, inverter freshness) ─────────────────────────
function tick() {
  const clockEl = document.getElementById('server-clock');
  if (clockEl) {
    try {
      clockEl.textContent = `${new Date().toLocaleTimeString(undefined, {
        timeZone: TZ,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      })} (${TZ})`;
    } catch {
      clockEl.textContent = new Date().toLocaleTimeString();
    }
  }

  const cd = document.getElementById('countdown');
  if (cd) {
    if (SCHEDULER_RUN_AT_MS !== null) {
      const remaining = Math.max(0, Math.round((SCHEDULER_RUN_AT_MS - Date.now()) / 1000));
      const m = Math.floor(remaining / 60);
      const s = String(remaining % 60).padStart(2, '0');
      cd.textContent = `${m}:${s}`;
    } else {
      cd.textContent = '—';
    }
  }

  if (CFG) refreshInverterUI();
}

// ── KPI Cards ─────────────────────────────────────────────────────────────
function renderKPIs(opt) {
  const netEl = document.getElementById('kpi-net-cost');
  const naiveEl = document.getElementById('kpi-naive-sub');
  const savEl = document.getElementById('kpi-savings');
  const costEl = document.getElementById('kpi-cost');
  const revEl = document.getElementById('kpi-rev-sub');
  const statusEl = document.getElementById('kpi-solver-status');
  const metaEl = document.getElementById('kpi-solver-meta');
  const parityEl = document.getElementById('kpi-parity-badge');

  if (!opt?.summary) {
    netEl.textContent = '—';
    naiveEl.textContent = t('dash.kpi_no_data');
    savEl.textContent = '—';
    savEl.className = 'kpi-value';
    costEl.textContent = '—';
    revEl.textContent = '—';
    statusEl.textContent = '—';
    statusEl.className = 'kpi-value';
    metaEl.textContent = '—';
    parityEl.hidden = true;
    return;
  }

  const s = opt.summary;
  const savings = Number(s.savings_eur ?? 0);
  netEl.textContent = `${Number(s.net_cost_eur ?? 0).toFixed(3)} EUR`;
  naiveEl.textContent = t('dash.kpi_naive', { val: Number(s.naive_net_cost_eur ?? 0).toFixed(3) });

  savEl.textContent = `${savings >= 0 ? '+' : ''}${savings.toFixed(3)} EUR`;
  savEl.className = `kpi-value ${savings > 0 ? 'ok' : savings < 0 ? 'warn' : ''}`;

  costEl.textContent = `${Number(s.total_cost_eur ?? 0).toFixed(3)} EUR`;
  revEl.textContent = t('dash.kpi_rev_sub', { val: Number(s.total_revenue_eur ?? 0).toFixed(3) });

  const ok = s.solver_status === 'optimal' || s.solver_status === 'optimal_inaccurate';
  statusEl.textContent = s.solver_status || '—';
  statusEl.className = `kpi-value ${ok ? 'ok' : 'warn'}`;
  metaEl.textContent = `${Number(s.solve_time_s ?? 0).toFixed(2)} s · ${s.objective || ''}`;

  if (s.parity_ok === true || s.parity_ok === false) {
    parityEl.hidden = false;
    parityEl.textContent = s.parity_ok ? `✓ ${t('dash.kpi_parity_ok')}` : `⚠ ${t('dash.kpi_parity_warn')}`;
    parityEl.className = `badge ${s.parity_ok ? 'ok' : 'warn'}`;
  } else {
    parityEl.hidden = true;
  }
}

// ── Inverter Cards ────────────────────────────────────────────────────────
function buildInverterCards(inverters, batteries) {
  const row = document.getElementById('inverter-row');
  row.replaceChildren();
  const batById = new Map((batteries || []).map((b) => [b.device_id, b]));

  for (const inv of inverters || []) {
    const bat = inv.battery_id ? batById.get(inv.battery_id) : null;
    const article = document.createElement('article');
    article.className = 'card inv-card unknown';
    article.id = `inv-card-${inv.device_id}`;

    const header = document.createElement('div');
    header.className = 'inv-card-header';

    const titleWrap = document.createElement('div');
    titleWrap.className = 'inv-title';

    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.id = `dot-${inv.device_id}`;
    dot.setAttribute('aria-hidden', 'true');

    const nameEl = document.createElement('span');
    nameEl.textContent = inv.device_id;
    titleWrap.append(dot, nameEl);

    if (inv.has_pv) {
      const pvBadge = document.createElement('span');
      pvBadge.className = 'badge warn';
      pvBadge.textContent = '☀ PV';
      titleWrap.append(pvBadge);
    }

    const actions = document.createElement('div');
    actions.className = 'inv-actions';

    const modeBadge = document.createElement('span');
    modeBadge.className = 'badge';
    modeBadge.id = `mode-${inv.device_id}`;
    modeBadge.textContent = `⏸ ${t('mode.0')}`;

    const gearLink = document.createElement('a');
    gearLink.className = 'icon-link';
    gearLink.href = '/config#inverters';
    gearLink.setAttribute('aria-label', `${t('dash.inv_settings')}: ${inv.device_id}`);
    const gearIcon = document.createElement('span');
    gearIcon.setAttribute('aria-hidden', 'true');
    gearIcon.textContent = '⚙';
    gearLink.append(gearIcon);

    actions.append(modeBadge, gearLink);
    header.append(titleWrap, actions);

    const socRow = document.createElement('div');
    socRow.className = 'inv-soc-row';

    const socVal = document.createElement('span');
    socVal.className = 'inv-soc-value';
    socVal.id = `soc-val-${inv.device_id}`;
    socVal.textContent = '— %';

    const ageBadge = document.createElement('span');
    ageBadge.className = 'badge';
    ageBadge.id = `age-${inv.device_id}`;
    ageBadge.textContent = t('dash.inv_no_data');
    socRow.append(socVal, ageBadge);

    const progress = document.createElement('progress');
    progress.className = 'inv-progress';
    progress.id = `soc-bar-${inv.device_id}`;
    progress.max = 100;
    progress.value = 0;
    progress.setAttribute('aria-label', `${inv.device_id} SoC`);

    const meta = document.createElement('div');
    meta.className = 'inv-meta';

    const tempSpan = document.createElement('span');
    tempSpan.id = `temp-${inv.device_id}`;
    tempSpan.hidden = true;
    meta.append(tempSpan);

    if (bat) {
      const cap = document.createElement('span');
      cap.textContent = t('dash.inv_cap', { wh: Math.round(bat.capacity_wh) });
      meta.append(cap);
    }

    const outSpan = document.createElement('span');
    outSpan.textContent = t('dash.inv_max_out', { w: Math.round(inv.max_ac_output_power_w) });
    meta.append(outSpan);

    if (inv.max_ac_charge_power_w > 0) {
      const chSpan = document.createElement('span');
      chSpan.textContent = t('dash.inv_max_ch', { w: Math.round(inv.max_ac_charge_power_w) });
      meta.append(chSpan);
    }

    article.append(header, socRow, progress, meta);
    row.append(article);
  }
}

function refreshInverterUI() {
  if (!CFG) return;
  const maxAgeSec = CFG.inverter_status_max_age_s;
  const now = Date.now();
  let allFresh = CFG.inverters.length > 0;

  for (const inv of CFG.inverters) {
    const raw = INVERTER_CACHE[inv.device_id];
    const card = document.getElementById(`inv-card-${inv.device_id}`);
    const dot = document.getElementById(`dot-${inv.device_id}`);
    const socVal = document.getElementById(`soc-val-${inv.device_id}`);
    const bar = document.getElementById(`soc-bar-${inv.device_id}`);
    const ageBadge = document.getElementById(`age-${inv.device_id}`);
    const modeBadge = document.getElementById(`mode-${inv.device_id}`);
    const tempEl = document.getElementById(`temp-${inv.device_id}`);
    if (!card) continue;

    if (!raw) {
      card.className = 'card inv-card unknown';
      dot.className = 'dot';
      socVal.textContent = '— %';
      bar.value = 0;
      bar.className = 'inv-progress';
      ageBadge.textContent = t('dash.inv_no_data');
      ageBadge.className = 'badge';
      modeBadge.textContent = `⏸ ${t('mode.0')}`;
      modeBadge.className = 'badge';
      tempEl.hidden = true;
      allFresh = false;
      continue;
    }

    const ageS = raw.age_s + (now - raw._received_at_ms) / 1000;
    const isFresh = ageS < maxAgeSec;
    const soc = Number(raw.soc);

    socVal.textContent = `${soc.toFixed(1)} %`;
    bar.value = Math.min(100, Math.max(0, soc));
    bar.className = `inv-progress${soc < 25 ? ' low' : ''}`;

    const modeInfo = MODE_META[raw.mode] || { icon: '?', key: 'mode.0' };
    modeBadge.textContent = `${modeInfo.icon} ${t(modeInfo.key)}`;
    modeBadge.className =
      raw.mode === 3 || raw.mode === 4
        ? 'badge info'
        : raw.mode === 1 || raw.mode === 2
          ? 'badge warn'
          : 'badge';

    if (raw.temperature_c != null) {
      tempEl.hidden = false;
      tempEl.textContent = `🌡 ${t('dash.inv_temp', { t: Number(raw.temperature_c).toFixed(1) })}`;
    } else {
      tempEl.hidden = true;
    }

    if (isFresh) {
      card.className = 'card inv-card fresh';
      dot.className = 'dot ok';
      ageBadge.className = 'badge ok';
      ageBadge.textContent = `${t('dash.inv_fresh')} · ${fmtAge(ageS)}`;
    } else if (ageS < maxAgeSec * 2) {
      card.className = 'card inv-card stale';
      dot.className = 'dot warn';
      ageBadge.className = 'badge warn';
      ageBadge.textContent = `${t('dash.inv_stale')} · ${fmtAge(ageS)}`;
      allFresh = false;
    } else {
      card.className = 'card inv-card unknown';
      dot.className = 'dot err';
      ageBadge.className = 'badge err';
      ageBadge.textContent = `${t('dash.inv_expired')} · ${fmtAge(ageS)}`;
      allFresh = false;
    }
  }

  document.getElementById('btn-optimize').disabled = !allFresh || BUSY;
}

// ── Appliance Forecasts ───────────────────────────────────────────────────
function renderAppliances() {
  const countEl = document.getElementById('appliance-count');
  const listEl = document.getElementById('appliance-list');
  if (!countEl || !listEl) return;

  countEl.textContent = String(APPLIANCE_FORECASTS.length);
  countEl.className = `badge${APPLIANCE_FORECASTS.length > 0 ? ' info' : ''}`;
  listEl.replaceChildren();

  if (!APPLIANCE_FORECASTS.length) {
    const p = document.createElement('p');
    p.className = 'muted';
    p.textContent = t('dash.appliances_empty');
    listEl.append(p);
    return;
  }

  for (const item of APPLIANCE_FORECASTS) {
    const row = document.createElement('div');
    row.className = 'appliance-item';
    const title = document.createElement('strong');
    title.textContent = item.appliance_id;
    const meta = document.createElement('span');
    meta.className = 'muted';
    meta.textContent = `${t('dash.appliances_slots', { count: item.slot_count })} · ${fmtShortTime(item.first_slot)} – ${fmtShortTime(item.last_slot)}`;
    row.append(title, meta);
    listEl.append(row);
  }
}

async function fetchAppliances() {
  try {
    APPLIANCE_FORECASTS = (await apiFetch('/api/appliance_load')) || [];
    renderAppliances();
  } catch {
    // Non-critical widget.
  }
}

// ── Vacation Mode ─────────────────────────────────────────────────────────
async function fetchVacationMode() {
  try {
    const data = await apiFetch('/api/vacation_mode');
    const toggle = document.getElementById('vacation-toggle');
    if (toggle && data) toggle.checked = Boolean(data.enabled);
  } catch {
    // ignore
  }
}

async function onVacationToggle(ev) {
  const enabled = Boolean(ev.target.checked);
  ev.target.disabled = true;
  try {
    await apiFetch('/api/vacation_mode', 'PUT', { enabled });
    showToast(enabled ? t('dash.vacation_on') : t('dash.vacation_off'), { variant: 'ok' });
  } catch (e) {
    ev.target.checked = !enabled;
    showToast(e.message, { variant: 'err' });
  } finally {
    ev.target.disabled = false;
  }
}

// ── Tabs & Charts ─────────────────────────────────────────────────────────
function tabLabel(id) {
  if (TAB_LABEL_KEYS[id]) return t(TAB_LABEL_KEYS[id]);
  if (id.startsWith('tab-inv-')) return `⚡ ${id.slice(8)}`;
  return id;
}

function buildTabs() {
  const predTabs = (CFG.visible_prediction_tabs || []).map((id) => ({ id }));
  const invTabs = (CFG.inverters || []).map((inv) => ({ id: `tab-inv-${inv.device_id}` }));
  TABS = [...predTabs, ...invTabs];

  if (!ACTIVE_TAB_ID || !TABS.some((tab) => tab.id === ACTIVE_TAB_ID)) {
    ACTIVE_TAB_ID = TABS[0]?.id || null;
  }

  const nav = document.getElementById('tabs-nav');
  const body = document.getElementById('tabs-content');
  nav.replaceChildren();
  body.replaceChildren();

  TABS.forEach((tab, idx) => {
    const isActive = tab.id === ACTIVE_TAB_ID;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tab-btn';
    btn.id = `btn-tab-${tab.id}`;
    btn.setAttribute('role', 'tab');
    btn.setAttribute('aria-selected', String(isActive));
    btn.setAttribute('aria-controls', `pane-${tab.id}`);
    btn.tabIndex = isActive ? 0 : -1;
    btn.textContent = tabLabel(tab.id);
    btn.addEventListener('click', () => showTab(tab.id));
    btn.addEventListener('keydown', (e) => {
      let nextIdx = null;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % TABS.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + TABS.length) % TABS.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = TABS.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        const nextTab = TABS[nextIdx];
        showTab(nextTab.id);
        document.getElementById(`btn-tab-${nextTab.id}`)?.focus();
      }
    });
    nav.append(btn);

    const pane = document.createElement('div');
    pane.className = `tab-pane${isActive ? ' active' : ''}`;
    pane.id = `pane-${tab.id}`;
    pane.setAttribute('role', 'tabpanel');
    pane.setAttribute('aria-labelledby', btn.id);

    const placeholder = document.createElement('div');
    placeholder.className = 'chart-placeholder';
    placeholder.id = `chart-${tab.id}`;
    placeholder.textContent = t('dash.no_chart');
    pane.append(placeholder);
    body.append(pane);
  });
}

function showChartMessage(el, message) {
  if (!el) return;
  el._plotly = false;
  el._dirty = false;
  el.style.height = '';
  el.style.minHeight = '';
  el.classList.add('chart-placeholder');
  el.textContent = message;
}

function showTab(id) {
  ACTIVE_TAB_ID = id;
  for (const tab of TABS) {
    const active = tab.id === id;
    const btn = document.getElementById(`btn-tab-${tab.id}`);
    if (btn) {
      btn.setAttribute('aria-selected', String(active));
      btn.tabIndex = active ? 0 : -1;
    }
    const pane = document.getElementById(`pane-${tab.id}`);
    if (pane) pane.className = `tab-pane${active ? ' active' : ''}`;
  }

  const el = document.getElementById(`chart-${id}`);
  if (!el) return;
  loadChartForTab(id).catch((e) => {
    setActionStatus(e.message, 'warn');
    showChartMessage(el, e.message);
  });
  if (el._dirty && CHART_DATA[id]) {
    renderChart(el, CHART_DATA[id]);
  } else if (el._plotly && window.Plotly) {
    window.Plotly.Plots.resize(el);
  }
}

function chartScopeForTab(tabId) {
  return tabId.startsWith('tab-inv-') ? OPT_CHART_SCOPE : PRED_CHART_SCOPE;
}

async function loadChartForTab(tabId, force = false) {
  const el = document.getElementById(`chart-${tabId}`);
  if (!el) return;
  const expectedScope = chartScopeForTab(tabId);
  const cached = CHART_DATA[tabId];
  if (!force && cached && cached._scope === expectedScope) {
    if (el._dirty || !el._plotly) await renderChart(el, cached);
    return;
  }

  const path = tabId.startsWith('tab-inv-')
    ? `/api/optimize/charts/${encodeURIComponent(tabId)}`
    : `/api/predictions/charts/${encodeURIComponent(tabId)}`;
  let data;
  try {
    data = await apiFetch(path);
  } catch (e) {
    showChartMessage(el, e.message || t('dash.no_chart'));
    throw e;
  }
  const fig = data.chart;
  fig._scope = data.chart_scope || expectedScope || null;
  CHART_DATA[tabId] = fig;
  HAS_ANY_CHART = true;
  await renderChart(el, fig);
}

async function renderChart(el, fig) {
  try {
    const plotly = await waitForPlotly();
    const hasPlot = Boolean(el._plotly);
    if (!hasPlot) el.replaceChildren();
    el.classList.remove('chart-placeholder');
    const h = fig.layout?.height || 400;
    el.style.height = `${h}px`;
    el.style.minHeight = `${h}px`;
    const themed = applyPlotlyTheme(fig);
    const plotFn = hasPlot ? plotly.react : plotly.newPlot;
    plotFn(el, themed.data, themed.layout, { responsive: true, displayModeBar: false });
    el._plotly = true;
    el._dirty = false;
  } catch (e) {
    showChartMessage(el, e.message || 'Chart render failed');
    setActionStatus(e.message || 'Chart render failed', 'err');
  }
}

// ── MQTT & Backend status ─────────────────────────────────────────────────
function applyMqttStatus(s) {
  MQTT_STATE = s || { enabled: false, connected: false };
  const dot = document.getElementById('mqtt-dot');
  const label = document.getElementById('mqtt-status');
  if (!dot || !label) return;
  if (!MQTT_STATE.enabled) {
    dot.className = 'dot';
    label.title = t('footer.mqtt_disabled');
  } else if (MQTT_STATE.connected) {
    dot.className = 'dot ok';
    label.title = t('footer.mqtt_on');
  } else {
    dot.className = 'dot err';
    label.title = t('footer.mqtt_off');
  }
}

function setBackendStatus(ok, tooltip) {
  const dot = document.getElementById('backend-dot');
  const label = document.getElementById('backend-status');
  if (!dot || !label) return;
  dot.className = `dot ${ok ? 'ok' : 'err'}`;
  label.title = tooltip || (ok ? t('footer.backend_ok') : t('footer.backend_err'));
}

async function pollBackendStatus() {
  try {
    const data = await apiFetch('/api/backend/status');
    if (data?.healthy) {
      const ts = data.server_time ? fmtTimestamp(data.server_time) : null;
      setBackendStatus(true, ts ? `${t('footer.backend_ok')} · ${ts}` : t('footer.backend_ok'));
      return;
    }
    setBackendStatus(false, t('footer.backend_err'));
  } catch (e) {
    setBackendStatus(false, `${t('footer.backend_err')}: ${e.message}`);
  }
}

// ── Chips ─────────────────────────────────────────────────────────────────
function updateOptChip(opt) {
  const chip = document.getElementById('chip-opt');
  const info = document.getElementById('last-opt-info');
  renderKPIs(opt);
  if (!opt?.summary) {
    chip.className = 'badge nav-chip';
    chip.textContent = t('dash.opt_chip_none');
    info.textContent = t('dash.no_opt');
    return;
  }
  const savings = Number(opt.summary.savings_eur ?? 0);
  const ok = opt.summary.solver_status === 'optimal' || opt.summary.solver_status === 'optimal_inaccurate';
  chip.className = `badge nav-chip ${ok ? 'ok' : 'warn'}`;
  chip.textContent = t('dash.opt_chip', {
    status: opt.summary.solver_status,
    savings: `${savings >= 0 ? '+' : ''}${savings.toFixed(3)}`,
  });
  info.textContent = t('dash.last_opt', {
    time: opt.summary.solved_at ? fmtTimestamp(opt.summary.solved_at) : '—',
    objective: opt.summary.objective || '',
    savings: savings.toFixed(3),
  });
}

// ── WebSocket ─────────────────────────────────────────────────────────────
function wsUrl() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/api/ws`;
}

function invalidateTabs(onlyPredictions = false) {
  for (const tab of TABS) {
    if (onlyPredictions && tab.id.startsWith('tab-inv-')) continue;
    const el = document.getElementById(`chart-${tab.id}`);
    if (el) el._dirty = true;
    delete CHART_DATA[tab.id];
  }
}

async function handleLiveEvent(msg) {
  if (!msg?.type) return;
  switch (msg.type) {
    case 'predictions_updated':
      if (msg.payload?.chart_scope) {
        PRED_CHART_SCOPE = msg.payload.chart_scope;
        invalidateTabs(true);
        setActionStatus(t('dash.pred_updated'), 'ok');
        fetchAppliances();
        if (ACTIVE_TAB_ID && !ACTIVE_TAB_ID.startsWith('tab-inv-')) {
          loadChartForTab(ACTIVE_TAB_ID, true).catch(() => {});
        }
      }
      break;
    case 'optimization_updated':
      if (msg.payload?.summary) {
        LAST_OPT = msg.payload;
        const scopes = msg.payload.chart_scope || {};
        if (scopes.prediction) PRED_CHART_SCOPE = scopes.prediction;
        if (scopes.optimization) OPT_CHART_SCOPE = scopes.optimization;
        invalidateTabs(false);
        updateOptChip(LAST_OPT);
        setActionStatus(t('dash.opt_updated'), 'ok');
        fetchAppliances();
        if (ACTIVE_TAB_ID) {
          loadChartForTab(ACTIVE_TAB_ID, true).catch(() => {});
        }
      }
      break;
    case 'inverter_status': {
      const s = msg.payload;
      if (s?.device_id) {
        INVERTER_CACHE[s.device_id] = { ...s, _received_at_ms: Date.now() };
        refreshInverterUI();
      }
      break;
    }
    case 'inverter_status_all':
      if (Array.isArray(msg.payload)) {
        for (const s of msg.payload) {
          if (s?.device_id) INVERTER_CACHE[s.device_id] = { ...s, _received_at_ms: Date.now() };
        }
        refreshInverterUI();
      }
      break;
    case 'scheduler_status':
      if (msg.payload?.run_at) {
        SCHEDULER_RUN_AT_MS = new Date(msg.payload.run_at).getTime();
      }
      break;
    case 'mqtt_status':
      if (msg.payload) applyMqttStatus(msg.payload);
      break;
    case 'vacation_mode_updated': {
      const toggle = document.getElementById('vacation-toggle');
      if (toggle && typeof msg.payload?.enabled === 'boolean') {
        toggle.checked = msg.payload.enabled;
      }
      break;
    }
    case 'config_updated': {
      const restart = Boolean(msg.payload?.restart_required);
      showToast(restart ? t('dash.config_reloaded_restart') : t('dash.config_reloaded'), {
        variant: restart ? 'warn' : 'ok',
      });
      await reloadBootstrap();
      break;
    }
  }
}

function connectWebSocket() {
  if (WS && (WS.readyState === WebSocket.OPEN || WS.readyState === WebSocket.CONNECTING)) return;
  try {
    WS = new WebSocket(wsUrl());
  } catch {
    setTimeout(connectWebSocket, WS_RETRY_MS);
    WS_RETRY_MS = Math.min(WS_RETRY_MS * 2, 30_000);
    return;
  }

  WS.onopen = () => {
    WS_RETRY_MS = 1000;
  };
  WS.onmessage = (ev) => {
    try {
      handleLiveEvent(JSON.parse(ev.data));
    } catch {
      // ignore invalid frame
    }
  };
  WS.onclose = () => {
    setTimeout(connectWebSocket, WS_RETRY_MS);
    WS_RETRY_MS = Math.min(WS_RETRY_MS * 2, 30_000);
  };
}

// ── Manual Actions ────────────────────────────────────────────────────────
async function triggerFetch() {
  if (BUSY) return;
  BUSY = true;
  setSpinner(true);
  setActionStatus(t('dash.fetching'));
  document.getElementById('btn-refresh').disabled = true;
  try {
    const data = await apiFetch('/api/predictions/fetch', 'POST', {
      timezone: TZ,
      include_charts: false,
    });
    PRED_CHART_SCOPE = data.chart_scope || PRED_CHART_SCOPE;
    invalidateTabs(true);
    setActionStatus(t('dash.pred_updated'), 'ok');
    showToast(t('dash.pred_updated'), { variant: 'ok' });
    if (ACTIVE_TAB_ID) await loadChartForTab(ACTIVE_TAB_ID, true);
    await fetchAppliances();
  } catch (e) {
    setActionStatus(e.message, 'err');
    showToast(e.message, { variant: 'err' });
  } finally {
    BUSY = false;
    setSpinner(false);
    document.getElementById('btn-refresh').disabled = false;
  }
}

async function triggerOptimize() {
  if (BUSY) return;
  BUSY = true;
  setSpinner(true);
  setActionStatus(t('dash.optimizing'));
  document.getElementById('btn-optimize').disabled = true;
  try {
    const data = await apiFetch('/api/optimize', 'POST', {
      timezone: TZ,
      include_charts: false,
      include_plans: false,
    });
    LAST_OPT = data;
    const scopes = data.chart_scope || {};
    if (scopes.prediction) PRED_CHART_SCOPE = scopes.prediction;
    if (scopes.optimization) OPT_CHART_SCOPE = scopes.optimization;
    invalidateTabs(false);
    updateOptChip(data);
    setActionStatus(data.status || t('dash.opt_updated'), 'ok');
    showToast(t('dash.opt_updated'), { variant: 'ok' });
    const firstInv = TABS.find((tab) => tab.id.startsWith('tab-inv-'));
    if (firstInv) {
      showTab(firstInv.id);
      await loadChartForTab(firstInv.id, true);
    }
  } catch (e) {
    setActionStatus(e.message, 'err');
    showToast(e.message, { variant: 'err' });
  } finally {
    BUSY = false;
    setSpinner(false);
    refreshInverterUI();
  }
}

// ── Bootstrap ─────────────────────────────────────────────────────────────
async function reloadBootstrap() {
  CFG = await apiFetch('/api/config');
  TZ = CFG.server_timezone || 'UTC';
  buildInverterCards(CFG.inverters, CFG.batteries);
  buildTabs();
  refreshInverterUI();
  if (ACTIVE_TAB_ID) {
    loadChartForTab(ACTIVE_TAB_ID, true).catch(() => {});
  }
}

function rerenderLocalizedUI() {
  if (CFG) {
    buildInverterCards(CFG.inverters, CFG.batteries);
    refreshInverterUI();
    for (const tab of TABS) {
      const btn = document.getElementById(`btn-tab-${tab.id}`);
      if (btn) btn.textContent = tabLabel(tab.id);
    }
  }
  updateOptChip(LAST_OPT);
  applyMqttStatus(MQTT_STATE);
  renderAppliances();
}

async function init() {
  initLangToggle(document.getElementById('lang-toggle'));
  initThemeToggle(document.getElementById('theme-toggle'));
  initNavbar(document.getElementById('site-header'));
  initSwitchFallbacks(document);
  initToggletips(document);

  document.getElementById('btn-refresh').addEventListener('click', triggerFetch);
  document.getElementById('btn-optimize').addEventListener('click', triggerOptimize);
  document.getElementById('vacation-toggle').addEventListener('change', onVacationToggle);

  onLangChange(rerenderLocalizedUI);
  onThemeChange(() => {
    for (const tab of TABS) {
      const el = document.getElementById(`chart-${tab.id}`);
      if (!el || !CHART_DATA[tab.id]) continue;
      if (tab.id === ACTIVE_TAB_ID) {
        renderChart(el, CHART_DATA[tab.id]);
      } else {
        el._dirty = true;
      }
    }
  });

  try {
    await reloadBootstrap();
    setBackendStatus(true, t('footer.backend_ok'));
    connectWebSocket();
    await Promise.all([fetchVacationMode(), fetchAppliances()]);

    await new Promise((resolve) => setTimeout(resolve, 1000));
    if (!HAS_ANY_CHART) {
      try {
        setActionStatus(t('dash.fetching'));
        const predData = await apiFetch('/api/predictions/fetch', 'POST', {
          timezone: TZ,
          include_charts: false,
        });
        PRED_CHART_SCOPE = predData.chart_scope || PRED_CHART_SCOPE;
        let loadedAny = false;
        const candidates = [
          ACTIVE_TAB_ID,
          ...TABS.map((tab) => tab.id).filter((id) => id !== ACTIVE_TAB_ID && !id.startsWith('tab-inv-')),
        ].filter(Boolean);
        for (const tabId of candidates) {
          try {
            await loadChartForTab(tabId, true);
            if (tabId !== ACTIVE_TAB_ID) showTab(tabId);
            loadedAny = true;
            break;
          } catch {
            // Try next available prediction tab.
          }
        }
        setActionStatus(loadedAny ? '' : t('dash.no_chart'), loadedAny ? '' : 'warn');
      } catch (e) {
        setActionStatus(e.message, 'warn');
      }
    }

    await pollBackendStatus();
    if (BACKEND_POLL_TIMER !== null) clearInterval(BACKEND_POLL_TIMER);
    BACKEND_POLL_TIMER = setInterval(pollBackendStatus, 10_000);
  } catch (e) {
    setBackendStatus(false, e.message);
    const row = document.getElementById('inverter-row');
    row.replaceChildren();
    const p = document.createElement('p');
    p.style.color = 'var(--err)';
    p.textContent = t('dash.init_failed', { msg: e.message });
    row.append(p);
    return;
  }

  setInterval(tick, 1000);
  tick();
}

document.addEventListener('DOMContentLoaded', init);
