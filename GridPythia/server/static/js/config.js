// GridPythia Full Configuration UI (ES module, zero build step).
import { initThemeToggle } from './theme.js';
import { applyTranslations, initLangToggle, onLangChange, t } from './i18n.js';
import {
  initDialogFallbacks,
  initNavbar,
  initSwitchFallbacks,
  initToggletips,
  initValidationSync,
  showToast,
} from './ui-primitives.js';

let loadedState = null; // FullConfigResponse
let extraSolverOpts = []; // [{ key, value }]
let batteries = []; // editable array matching BatteryParameters + UI modes
let inverters = []; // editable array matching InverterParameters
let isDirty = false;
let currentYamlPreview = '';
let validationSync = null;

// ── Utilities ─────────────────────────────────────────────────────────────
function parseOptionalNumber(raw) {
  const s = String(raw ?? '').trim();
  if (s === '') return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function parseSolverOptValue(raw) {
  const s = String(raw ?? '').trim();
  if (s === 'true') return true;
  if (s === 'false') return false;
  if (s !== '' && Number.isFinite(Number(s))) return Number(s);
  return raw;
}

function socToEditorModel(limit) {
  if (limit && typeof limit === 'object' && !Array.isArray(limit)) {
    const rows = Object.entries(limit)
      .map(([temp, soc]) => ({ temp: Number(temp), soc: Number(soc) }))
      .sort((a, b) => a.temp - b.temp);
    return { mode: 'table', fixed: rows[0]?.soc ?? 20, rows: rows.length ? rows : [{ temp: 10, soc: 20 }] };
  }
  return { mode: 'fixed', fixed: Number(limit ?? 0), rows: [{ temp: 10, soc: Number(limit ?? 0) }] };
}

function editorModelToSoc(model) {
  if (model.mode === 'table') {
    const out = {};
    for (const row of model.rows) {
      if (!Number.isFinite(row.temp) || !Number.isFinite(row.soc)) continue;
      out[row.temp] = Math.round(row.soc);
    }
    return out;
  }
  return Math.round(Number(model.fixed));
}

function markDirty(dirty = true) {
  isDirty = dirty;
  const indicator = document.getElementById('dirty-indicator');
  const discardBtn = document.getElementById('btn-discard');
  if (indicator) {
    indicator.textContent = dirty ? t('cfg.dirty') : t('cfg.clean');
    indicator.className = `badge${dirty ? ' warn' : ' ok'}`;
  }
  if (discardBtn) discardBtn.disabled = !dirty;
}

function makeField({ label, id, type = 'text', value = '', step, min, max, required = false, hint = '', extra = {} }) {
  const wrap = document.createElement('div');
  wrap.className = 'field';
  const lbl = document.createElement('label');
  lbl.htmlFor = id;
  lbl.textContent = label;
  wrap.append(lbl);
  if (hint) {
    const h = document.createElement('span');
    h.className = 'hint';
    h.id = `${id}-hint`;
    h.textContent = hint;
    wrap.append(h);
  }
  const input = document.createElement('input');
  input.type = type;
  input.id = id;
  input.value = value ?? '';
  if (step !== undefined) input.step = String(step);
  if (min !== undefined) input.min = String(min);
  if (max !== undefined) input.max = String(max);
  if (required) input.required = true;
  if (hint) input.setAttribute('aria-describedby', `${id}-hint`);
  for (const [k, v] of Object.entries(extra)) {
    input.setAttribute(k, String(v));
  }
  wrap.append(input);
  return { wrap, input };
}

function makeSwitch({ label, id, checked = false }) {
  const lbl = document.createElement('label');
  lbl.className = 'switch-control';
  lbl.htmlFor = id;
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.id = id;
  input.setAttribute('switch', '');
  input.checked = Boolean(checked);
  const span = document.createElement('span');
  span.textContent = label;
  lbl.append(input, span);
  return { wrap: lbl, input };
}

// ── Conditional visibility ────────────────────────────────────────────────
function syncConditionalSections() {
  const ep = document.getElementById('ep-provider').value;
  document.getElementById('ep-energycharts-group').hidden = ep !== 'EnergyCharts';
  document.getElementById('ep-epex-group').hidden = ep !== 'EpexPredictor';

  const chargesLabel = document.getElementById('ep-charges-label');
  const chargesHint = document.getElementById('ep-charges-hint');
  if (ep === 'Fixed') {
    chargesLabel.textContent = t('cfg.charges_kwh_fixed');
    chargesHint.textContent = t('cfg.charges_hint_fixed');
  } else {
    chargesLabel.textContent = t('cfg.charges_kwh_spot');
    chargesHint.textContent = t('cfg.charges_hint_spot');
  }

  const pvProv = document.getElementById('pv-provider').value;
  document.getElementById('pv-openmeteo-group').hidden = pvProv !== 'OpenMeteo';

  const weatherOn = document.getElementById('weather-enabled').checked;
  document.getElementById('weather-fields').hidden = !weatherOn;

  syncUpdateButtonState();
}

function syncUpdateButtonState() {
  const btn = document.getElementById('btn-update-now');
  const msg = document.getElementById('update-status-msg');
  if (!btn || !msg) return;

  const savedMode = loadedState?.config?.server?.update?.mode ?? 'off';
  const savedBranch = loadedState?.config?.server?.update?.branch ?? 'master';
  const savedRemote = loadedState?.config?.server?.update?.remote ?? 'origin';
  const curMode = document.getElementById('upd-mode').value;
  const curBranch = document.getElementById('upd-branch').value.trim();
  const curRemote = document.getElementById('upd-remote').value.trim();

  const updateChanged =
    loadedState &&
    (savedMode !== curMode || savedBranch !== curBranch || savedRemote !== curRemote);

  if (updateChanged) {
    btn.disabled = true;
    msg.textContent = t('cfg.update_save_first');
  } else if (savedMode === 'off') {
    btn.disabled = true;
    msg.textContent = t('cfg.update_disabled_hint');
  } else {
    btn.disabled = false;
    if (
      msg.textContent === t('cfg.update_save_first') ||
      msg.textContent === t('cfg.update_disabled_hint')
    ) {
      msg.textContent = '';
    }
  }
}

async function waitForServerRestart() {
  await new Promise((resolve) => setTimeout(resolve, 3000));
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    try {
      const res = await fetch('/api/backend/status', { cache: 'no-store' });
      if (res.ok) {
        const data = await res.json();
        if (data?.healthy) {
          const msg = document.getElementById('update-status-msg');
          if (msg) msg.textContent = t('cfg.update_reconnected');
          showToast(t('cfg.update_reconnected'), { variant: 'ok' });
          setTimeout(() => window.location.reload(), 600);
          return;
        }
      }
    } catch {
      // Server still restarting.
    }
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
}

async function onUpdateNowClick() {
  const btn = document.getElementById('btn-update-now');
  const msg = document.getElementById('update-status-msg');
  if (!btn || !msg) return;

  if (loadedState?.config?.server?.update?.mode === 'off') {
    msg.textContent = t('cfg.update_disabled_hint');
    showToast(t('cfg.update_disabled_hint'), { variant: 'warn' });
    return;
  }

  btn.disabled = true;
  msg.textContent = t('cfg.update_checking');
  let restarting = false;
  try {
    const res = await fetch('/api/update/run', { method: 'POST' });
    const data = await res.json().catch(() => ({ detail: res.statusText }));
    if (!res.ok) {
      const errText = data.detail || res.statusText;
      msg.textContent = errText;
      showToast(errText, { variant: 'err' });
      return;
    }

    if (data.status === 'updating') {
      restarting = true;
      const txt = t('cfg.update_restarting', { ref: data.ref || data.branch });
      msg.textContent = txt;
      showToast(txt, { variant: 'ok', persistent: true });
      await waitForServerRestart();
      return;
    }

    if (data.status === 'up_to_date') {
      msg.textContent = t('cfg.update_up_to_date');
      showToast(t('cfg.update_up_to_date'), { variant: 'ok' });
    } else if (data.status === 'disabled' || data.status === 'skipped') {
      msg.textContent = data.message;
      showToast(data.message, { variant: 'warn' });
    } else {
      msg.textContent = data.message;
      showToast(data.message, { variant: 'err' });
    }
  } catch (e) {
    msg.textContent = e.message;
    showToast(e.message, { variant: 'err' });
  } finally {
    if (!restarting) syncUpdateButtonState();
  }
}

function syncIdReferences() {
  const invList = document.getElementById('inverter-id-options');
  if (invList) {
    invList.replaceChildren();
    for (const inv of inverters) {
      if (!inv.device_id) continue;
      const opt = document.createElement('option');
      opt.value = inv.device_id;
      invList.append(opt);
    }
  }
  const batIds = batteries.map((b) => b.device_id).filter(Boolean);
  for (const sel of document.querySelectorAll('select[data-inv-battery-select]')) {
    const prev = sel.value;
    sel.replaceChildren();
    const noneOpt = document.createElement('option');
    noneOpt.value = '';
    noneOpt.textContent = t('common.none');
    sel.append(noneOpt);
    for (const id of batIds) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = id;
      sel.append(opt);
    }
    if (prev && !batIds.includes(prev)) {
      const custom = document.createElement('option');
      custom.value = prev;
      custom.textContent = prev;
      sel.append(custom);
    }
    sel.value = prev;
  }
}

// ── Render extra solver options ───────────────────────────────────────────
function renderSolverExtraOpts() {
  const list = document.getElementById('solver-extra-list');
  list.replaceChildren();
  extraSolverOpts.forEach((entry, idx) => {
    const row = document.createElement('div');
    row.className = 'kv-row';

    const kInput = document.createElement('input');
    kInput.type = 'text';
    kInput.value = entry.key;
    kInput.placeholder = t('cfg.opt_key');
    kInput.setAttribute('aria-label', `${t('cfg.opt_key')} ${idx + 1}`);
    kInput.addEventListener('input', () => {
      entry.key = kInput.value;
      markDirty(true);
    });

    const vInput = document.createElement('input');
    vInput.type = 'text';
    vInput.value = entry.value;
    vInput.placeholder = t('cfg.opt_val');
    vInput.setAttribute('aria-label', `${t('cfg.opt_val')} ${idx + 1}`);
    vInput.addEventListener('input', () => {
      entry.value = vInput.value;
      markDirty(true);
    });

    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'btn btn-sm btn-danger';
    rm.textContent = '×';
    rm.setAttribute('aria-label', `${t('common.remove')} ${entry.key || idx + 1}`);
    rm.addEventListener('click', () => {
      extraSolverOpts.splice(idx, 1);
      renderSolverExtraOpts();
      markDirty(true);
    });

    row.append(kInput, vInput, rm);
    list.append(row);
  });
}

// ── Render SoC Limit Editor (fixed or temperature table) ──────────────────
function buildSocEditor(labelText, model, idPrefix, onChange) {
  const fieldset = document.createElement('fieldset');
  const legendRow = document.createElement('div');
  legendRow.className = 'field-label-row';

  const legend = document.createElement('legend');
  legend.className = 'subsection-title';
  legend.textContent = labelText;

  const tipId = `${idPrefix}-tip`;
  const tipBtn = document.createElement('button');
  tipBtn.type = 'button';
  tipBtn.className = 'toggletip-btn';
  tipBtn.setAttribute('interestfor', tipId);
  tipBtn.setAttribute('popovertarget', tipId);
  tipBtn.setAttribute('popovertargetaction', 'show');
  tipBtn.setAttribute('aria-label', `${labelText} info`);
  tipBtn.textContent = '?';

  const tipDiv = document.createElement('div');
  tipDiv.id = tipId;
  tipDiv.setAttribute('popover', 'hint');
  tipDiv.textContent = t('cfg.soc_table_help');

  legendRow.append(legend, tipBtn, tipDiv);
  fieldset.append(legendRow);

  const modeSelect = document.createElement('select');
  modeSelect.setAttribute('aria-label', `${labelText} mode`);
  const optFixed = new Option(t('cfg.soc_mode_fixed'), 'fixed');
  const optTable = new Option(t('cfg.soc_mode_table'), 'table');
  modeSelect.append(optFixed, optTable);
  modeSelect.value = model.mode;

  const body = document.createElement('div');
  body.className = 'mt-2';

  const renderBody = () => {
    body.replaceChildren();
    if (model.mode === 'fixed') {
      const f = makeField({
        label: `${labelText} [%]`,
        id: `${idPrefix}-fixed`,
        type: 'number',
        value: model.fixed,
        step: 1,
        min: 0,
        max: 100,
        required: true,
      });
      f.input.addEventListener('input', () => {
        model.fixed = Number(f.input.value);
        onChange();
      });
      body.append(f.wrap);
    } else {
      const kvList = document.createElement('div');
      kvList.className = 'kv-list';
      model.rows.forEach((row, rIdx) => {
        const kv = document.createElement('div');
        kv.className = 'kv-row';

        const tempIn = document.createElement('input');
        tempIn.type = 'number';
        tempIn.step = 'any';
        tempIn.value = row.temp;
        tempIn.required = true;
        tempIn.setAttribute('aria-label', `${t('cfg.temp_c')} ${rIdx + 1}`);
        tempIn.placeholder = t('cfg.temp_c');
        tempIn.addEventListener('input', () => {
          row.temp = Number(tempIn.value);
          onChange();
        });

        const socIn = document.createElement('input');
        socIn.type = 'number';
        socIn.step = '1';
        socIn.min = '0';
        socIn.max = '100';
        socIn.value = row.soc;
        socIn.required = true;
        socIn.setAttribute('aria-label', `${t('cfg.soc_pct')} ${rIdx + 1}`);
        socIn.placeholder = t('cfg.soc_pct');
        socIn.addEventListener('input', () => {
          row.soc = Number(socIn.value);
          onChange();
        });

        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'btn btn-sm btn-danger';
        rm.textContent = '×';
        rm.setAttribute('aria-label', `${t('common.remove')} ${rIdx + 1}`);
        rm.addEventListener('click', () => {
          model.rows.splice(rIdx, 1);
          renderBody();
          onChange();
        });

        kv.append(tempIn, socIn, rm);
        kvList.append(kv);
      });

      const addBtn = document.createElement('button');
      addBtn.type = 'button';
      addBtn.className = 'btn btn-sm mt-2';
      addBtn.textContent = `+ ${t('cfg.add_point')}`;
      addBtn.addEventListener('click', () => {
        const lastTemp = model.rows.length ? model.rows[model.rows.length - 1].temp + 10 : 10;
        const lastSoc = model.rows.length ? model.rows[model.rows.length - 1].soc : model.fixed;
        model.rows.push({ temp: lastTemp, soc: lastSoc });
        renderBody();
        onChange();
      });

      body.append(kvList, addBtn);
    }
  };

  modeSelect.addEventListener('change', () => {
    model.mode = modeSelect.value;
    if (model.mode === 'table' && !model.rows.length) {
      model.rows.push({ temp: 10, soc: model.fixed });
    }
    renderBody();
    onChange();
  });

  renderBody();
  fieldset.append(modeSelect, body);
  return fieldset;
}

// ── Render Batteries ──────────────────────────────────────────────────────
function renderBatteries() {
  const container = document.getElementById('batteries-list');
  container.replaceChildren();

  batteries.forEach((bat, idx) => {
    const details = document.createElement('details');
    details.className = 'panel';
    details.open = true;

    const summary = document.createElement('summary');
    summary.textContent = t('cfg.battery_label', { id: bat.device_id || `#${idx + 1}` });
    details.append(summary);

    const body = document.createElement('div');
    body.className = 'panel-body';

    const grid = document.createElement('div');
    grid.className = 'field-grid-compact';

    const idField = makeField({
      label: t('cfg.device_id'),
      id: `bat-${idx}-id`,
      value: bat.device_id,
      required: true,
      extra: { autocorrect: 'off', autocapitalize: 'none', spellcheck: 'false' },
    });
    idField.input.addEventListener('input', () => {
      bat.device_id = idField.input.value.trim();
      summary.textContent = t('cfg.battery_label', { id: bat.device_id || `#${idx + 1}` });
      syncIdReferences();
      markDirty(true);
    });

    const capField = makeField({
      label: t('cfg.capacity_wh'),
      id: `bat-${idx}-cap`,
      type: 'number',
      value: bat.capacity_wh,
      step: 1,
      min: 1,
      required: true,
    });
    capField.input.addEventListener('input', () => {
      bat.capacity_wh = Number(capField.input.value);
      markDirty(true);
    });

    const initSocField = makeField({
      label: t('cfg.initial_soc'),
      id: `bat-${idx}-init-soc`,
      type: 'number',
      value: bat.initial_soc_percentage,
      step: 1,
      min: 0,
      max: 100,
      required: true,
    });
    initSocField.input.addEventListener('input', () => {
      bat.initial_soc_percentage = Number(initSocField.input.value);
      markDirty(true);
    });

    const chEffField = makeField({
      label: t('cfg.charging_eff'),
      id: `bat-${idx}-cheff`,
      type: 'number',
      value: bat.charging_efficiency,
      step: 'any',
      min: 0.01,
      max: 1,
      required: true,
    });
    chEffField.input.addEventListener('input', () => {
      bat.charging_efficiency = Number(chEffField.input.value);
      markDirty(true);
    });

    const disEffField = makeField({
      label: t('cfg.discharging_eff'),
      id: `bat-${idx}-diseff`,
      type: 'number',
      value: bat.discharging_efficiency,
      step: 'any',
      min: 0.01,
      max: 1,
      required: true,
    });
    disEffField.input.addEventListener('input', () => {
      bat.discharging_efficiency = Number(disEffField.input.value);
      markDirty(true);
    });

    const maxChField = makeField({
      label: t('cfg.max_charge_w'),
      id: `bat-${idx}-maxch`,
      type: 'number',
      value: bat.max_charge_power_w,
      step: 'any',
      min: 0,
      required: true,
    });
    maxChField.input.addEventListener('input', () => {
      bat.max_charge_power_w = Number(maxChField.input.value);
      markDirty(true);
    });

    const maxDisField = makeField({
      label: t('cfg.max_discharge_w'),
      id: `bat-${idx}-maxdis`,
      type: 'number',
      value: bat.max_discharge_power_w,
      step: 'any',
      min: 0,
      required: true,
    });
    maxDisField.input.addEventListener('input', () => {
      bat.max_discharge_power_w = Number(maxDisField.input.value);
      markDirty(true);
    });

    const termTargetField = makeField({
      label: t('cfg.terminal_target'),
      id: `bat-${idx}-term-target`,
      type: 'number',
      value: bat.terminal_soc_target_percentage ?? '',
      step: 'any',
      min: 0,
      max: 100,
      hint: t('cfg.terminal_hint'),
    });
    termTargetField.input.addEventListener('input', () => {
      bat.terminal_soc_target_percentage = parseOptionalNumber(termTargetField.input.value);
      markDirty(true);
    });

    const termPenaltyField = makeField({
      label: t('cfg.terminal_penalty'),
      id: `bat-${idx}-term-pen`,
      type: 'number',
      value: bat.terminal_soc_penalty_eur_per_percentage_point ?? 0,
      step: 'any',
      min: 0,
    });
    termPenaltyField.input.addEventListener('input', () => {
      bat.terminal_soc_penalty_eur_per_percentage_point = Number(termPenaltyField.input.value || 0);
      markDirty(true);
    });

    grid.append(
      idField.wrap,
      capField.wrap,
      initSocField.wrap,
      chEffField.wrap,
      disEffField.wrap,
      maxChField.wrap,
      maxDisField.wrap,
      termTargetField.wrap,
      termPenaltyField.wrap,
    );

    const socGrid = document.createElement('div');
    socGrid.className = 'field-grid';
    socGrid.append(
      buildSocEditor(t('cfg.min_soc'), bat._minSoc, `bat-${idx}-min`, () => markDirty(true)),
      buildSocEditor(t('cfg.max_soc'), bat._maxSoc, `bat-${idx}-max`, () => markDirty(true)),
    );

    const footer = document.createElement('div');
    footer.className = 'panel-footer-row';
    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'btn btn-sm btn-danger';
    rmBtn.textContent = t('cfg.remove_battery');
    rmBtn.addEventListener('click', () => {
      batteries.splice(idx, 1);
      renderBatteries();
      syncIdReferences();
      markDirty(true);
    });
    footer.append(rmBtn);

    body.append(grid, socGrid, footer);
    details.append(body);
    container.append(details);
  });

  initToggletips(container);
}

// ── Render Inverters ──────────────────────────────────────────────────────
function renderInverters() {
  const container = document.getElementById('inverters-list');
  container.replaceChildren();

  inverters.forEach((inv, idx) => {
    const details = document.createElement('details');
    details.className = 'panel';
    details.open = true;

    const summary = document.createElement('summary');
    summary.textContent = t('cfg.inverter_label', { id: inv.device_id || `#${idx + 1}` });
    details.append(summary);

    const body = document.createElement('div');
    body.className = 'panel-body';

    const grid = document.createElement('div');
    grid.className = 'field-grid-compact';

    const idField = makeField({
      label: t('cfg.device_id'),
      id: `inv-${idx}-id`,
      value: inv.device_id,
      required: true,
      extra: { autocorrect: 'off', autocapitalize: 'none', spellcheck: 'false' },
    });
    idField.input.addEventListener('input', () => {
      inv.device_id = idField.input.value.trim();
      summary.textContent = t('cfg.inverter_label', { id: inv.device_id || `#${idx + 1}` });
      syncIdReferences();
      markDirty(true);
    });

    const batWrap = document.createElement('div');
    batWrap.className = 'field';
    const batLbl = document.createElement('label');
    batLbl.htmlFor = `inv-${idx}-bat`;
    batLbl.textContent = t('cfg.battery_id');
    const batSel = document.createElement('select');
    batSel.id = `inv-${idx}-bat`;
    batSel.setAttribute('data-inv-battery-select', '1');
    const noneOpt = new Option(t('common.none'), '');
    batSel.append(noneOpt);
    for (const b of batteries) {
      if (b.device_id) batSel.append(new Option(b.device_id, b.device_id));
    }
    if (inv.battery_id && !batteries.some((b) => b.device_id === inv.battery_id)) {
      batSel.append(new Option(inv.battery_id, inv.battery_id));
    }
    batSel.value = inv.battery_id || '';
    batSel.addEventListener('change', () => {
      inv.battery_id = batSel.value || null;
      markDirty(true);
    });
    batWrap.append(batLbl, batSel);

    const minOut = makeField({
      label: t('cfg.min_ac_out'),
      id: `inv-${idx}-minout`,
      type: 'number',
      value: inv.min_ac_output_power_w,
      step: 'any',
      min: 0,
      required: true,
    });
    minOut.input.addEventListener('input', () => {
      inv.min_ac_output_power_w = Number(minOut.input.value);
      markDirty(true);
    });

    const maxOut = makeField({
      label: t('cfg.max_ac_out'),
      id: `inv-${idx}-maxout`,
      type: 'number',
      value: inv.max_ac_output_power_w,
      step: 'any',
      min: 0,
      required: true,
    });
    maxOut.input.addEventListener('input', () => {
      inv.max_ac_output_power_w = Number(maxOut.input.value);
      markDirty(true);
    });

    const maxCh = makeField({
      label: t('cfg.max_ac_charge'),
      id: `inv-${idx}-maxch`,
      type: 'number',
      value: inv.max_ac_charge_power_w,
      step: 'any',
      min: 0,
      required: true,
    });
    maxCh.input.addEventListener('input', () => {
      inv.max_ac_charge_power_w = Number(maxCh.input.value);
      markDirty(true);
    });

    const dcAc = makeField({
      label: t('cfg.dc_to_ac_eff'),
      id: `inv-${idx}-dcac`,
      type: 'number',
      value: inv.dc_to_ac_efficiency,
      step: 'any',
      min: 0,
      max: 1,
      required: true,
    });
    dcAc.input.addEventListener('input', () => {
      inv.dc_to_ac_efficiency = Number(dcAc.input.value);
      markDirty(true);
    });

    const acDc = makeField({
      label: t('cfg.ac_to_dc_eff'),
      id: `inv-${idx}-acdc`,
      type: 'number',
      value: inv.ac_to_dc_efficiency,
      step: 'any',
      min: 0,
      max: 1,
      required: true,
    });
    acDc.input.addEventListener('input', () => {
      inv.ac_to_dc_efficiency = Number(acDc.input.value);
      markDirty(true);
    });

    const swCost = makeField({
      label: t('cfg.mode_switch_cost'),
      id: `inv-${idx}-swcost`,
      type: 'number',
      value: inv.mode_switch_cost,
      step: 'any',
      min: 0,
      required: true,
    });
    swCost.input.addEventListener('input', () => {
      inv.mode_switch_cost = Number(swCost.input.value);
      markDirty(true);
    });

    const actCons = makeField({
      label: t('cfg.active_consumption'),
      id: `inv-${idx}-cons`,
      type: 'number',
      value: inv.active_inverter_consumption_w,
      step: 'any',
      min: 0,
      required: true,
    });
    actCons.input.addEventListener('input', () => {
      inv.active_inverter_consumption_w = Number(actCons.input.value);
      markDirty(true);
    });

    grid.append(
      idField.wrap,
      batWrap,
      minOut.wrap,
      maxOut.wrap,
      maxCh.wrap,
      dcAc.wrap,
      acDc.wrap,
      swCost.wrap,
      actCons.wrap,
    );

    const switchesRow = document.createElement('div');
    switchesRow.className = 'flex-row';
    const hasPvSw = makeSwitch({ label: t('cfg.has_pv'), id: `inv-${idx}-pv`, checked: inv.has_pv });
    hasPvSw.input.addEventListener('change', () => {
      inv.has_pv = hasPvSw.input.checked;
      markDirty(true);
    });
    const zfiSw = makeSwitch({ label: t('cfg.zero_feed_in'), id: `inv-${idx}-zfi`, checked: inv.zero_feed_in });
    zfiSw.input.addEventListener('change', () => {
      inv.zero_feed_in = zfiSw.input.checked;
      markDirty(true);
    });
    switchesRow.append(hasPvSw.wrap, zfiSw.wrap);

    const footer = document.createElement('div');
    footer.className = 'panel-footer-row';
    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'btn btn-sm btn-danger';
    rmBtn.textContent = t('cfg.remove_inverter');
    rmBtn.addEventListener('click', () => {
      inverters.splice(idx, 1);
      renderInverters();
      syncIdReferences();
      markDirty(true);
    });
    footer.append(rmBtn);

    body.append(grid, switchesRow, footer);
    details.append(body);
    container.append(details);
  });

  initSwitchFallbacks(container);
}

// ── Populate form from API payload ────────────────────────────────────────
function populateForm(data) {
  loadedState = data;
  const cfg = data.config;
  const pred = cfg.prediction;
  const opt = cfg.optimization;
  const srv = cfg.server;

  document.getElementById('pred-lat').value = pred.latitude;
  document.getElementById('pred-lon').value = pred.longitude;
  document.getElementById('pred-horizon').value = pred.horizon;
  document.getElementById('pred-dt').value = pred.dt_hours;

  document.getElementById('ep-provider').value = pred.electricprice.provider;
  document.getElementById('ep-charges').value = pred.electricprice.charges_kwh;
  document.getElementById('ep-vat').value = pred.electricprice.vat_rate;
  document.getElementById('ep-ttl').value = pred.electricprice.cache_ttl_hours ?? '';
  document.getElementById('ep-ec-zone').value = pred.electricprice.energycharts?.bidding_zone ?? 'DE-LU';
  document.getElementById('ep-epex-region').value = pred.electricprice.epexpredictor?.region ?? 'DE';
  document.getElementById('ep-epex-url').value = pred.electricprice.epexpredictor?.base_url ?? '';

  document.getElementById('fit-provider').value = pred.feedintariff.provider;
  document.getElementById('fit-tariff').value = pred.feedintariff.tariff_kwh;
  document.getElementById('fit-ttl').value = pred.feedintariff.cache_ttl_hours ?? '';

  document.getElementById('load-provider').value = pred.load.provider;
  document.getElementById('load-path').value = pred.load.path ?? '';
  document.getElementById('load-country').value = pred.load.country ?? '';
  document.getElementById('load-subdiv').value = pred.load.subdivision ?? '';
  document.getElementById('load-vac-pct').value = pred.load.vacation_percentile ?? 5;
  document.getElementById('load-ttl').value = pred.load.cache_ttl_hours ?? '';

  document.getElementById('pv-provider').value = pred.pvforecast.provider;
  document.getElementById('pv-ttl').value = pred.pvforecast.cache_ttl_hours ?? '';
  document.getElementById('pv-inv-id').value = pred.pvforecast.plane.inverter_id;
  document.getElementById('pv-peak').value = pred.pvforecast.plane.peak_kw;
  document.getElementById('pv-tilt').value = pred.pvforecast.plane.tilt;
  document.getElementById('pv-azimuth').value = pred.pvforecast.plane.azimuth;
  document.getElementById('pv-loss').value = pred.pvforecast.plane.loss_pct;
  document.getElementById('pv-horizon').value = (pred.pvforecast.plane.userhorizon || []).join(', ');

  document.getElementById('om-damp-m').value = pred.pvforecast.openmeteo.damping_morning;
  document.getElementById('om-damp-e').value = pred.pvforecast.openmeteo.damping_evening;
  document.getElementById('om-shading').checked = Boolean(pred.pvforecast.openmeteo.partial_shading);
  document.getElementById('om-model').value = pred.pvforecast.openmeteo.weather_model ?? '';
  document.getElementById('om-api-key').value = '';
  document.getElementById('om-key-clear').checked = false;
  document.getElementById('om-key-saved-badge').hidden = !data.has_openmeteo_api_key;

  document.getElementById('weather-enabled').checked = Boolean(data.weather_enabled);
  document.getElementById('weather-provider').value = pred.weather?.provider ?? 'OpenMeteo';
  document.getElementById('weather-ttl').value = pred.weather?.cache_ttl_hours ?? '';

  document.getElementById('solver-provider').value = opt.solver.provider;
  document.getElementById('solver-objective').value = opt.solver.objective;
  const solverOpts = { ...(opt.solver.solver_opts || {}) };
  document.getElementById('solver-time-limit').value = solverOpts.time_limit ?? '';
  document.getElementById('solver-mip-gap').value = solverOpts.mip_rel_gap ?? '';
  delete solverOpts.time_limit;
  delete solverOpts.mip_rel_gap;
  extraSolverOpts = Object.entries(solverOpts).map(([key, value]) => ({ key, value: String(value) }));
  renderSolverExtraOpts();

  batteries = (opt.batteries || []).map((b) => ({
    ...b,
    _minSoc: socToEditorModel(b.min_soc_percentage),
    _maxSoc: socToEditorModel(b.max_soc_percentage),
  }));
  inverters = (opt.inverters || []).map((inv) => ({ ...inv }));
  renderBatteries();
  renderInverters();
  syncIdReferences();

  document.getElementById('srv-tz').value = srv.timezone;
  document.getElementById('srv-max-age').value = srv.inverter_status_max_age_s;
  document.getElementById('srv-host').value = srv.bind_host;
  document.getElementById('srv-port').value = srv.bind_port;
  document.getElementById('sched-interval').value = String(srv.scheduler.optimization_interval_minutes);
  document.getElementById('sched-buf').value = srv.scheduler.dispatch_buffer_seconds;
  document.getElementById('sched-buf-max').value = srv.scheduler.dispatch_buffer_max_seconds;

  document.getElementById('mqtt-enabled').checked = Boolean(srv.mqtt.enabled);
  document.getElementById('mqtt-broker').value = srv.mqtt.broker;
  document.getElementById('mqtt-client-id').value = srv.mqtt.client_id;
  document.getElementById('mqtt-prefix').value = srv.mqtt.topic_prefix;
  document.getElementById('mqtt-user').value = srv.mqtt.username ?? '';
  document.getElementById('mqtt-pass').value = '';
  document.getElementById('mqtt-pass-clear').checked = false;
  document.getElementById('mqtt-pass-saved-badge').hidden = !data.has_mqtt_password;

  document.getElementById('upd-mode').value = srv.update.mode;
  document.getElementById('upd-branch').value = srv.update.branch;
  document.getElementById('upd-remote').value = srv.update.remote;

  currentYamlPreview = data.yaml_preview || '';
  syncConditionalSections();
  markDirty(false);
  clearErrorSummary();
  validationSync?.syncAll();
}

// ── Build request payload from DOM ────────────────────────────────────────
function buildPayload() {
  const horizonRaw = document.getElementById('pv-horizon').value.trim();
  const userhorizon = horizonRaw
    ? horizonRaw
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n))
    : [];

  const solverOpts = {};
  const tl = parseOptionalNumber(document.getElementById('solver-time-limit').value);
  const gap = parseOptionalNumber(document.getElementById('solver-mip-gap').value);
  if (tl !== null) solverOpts.time_limit = tl;
  if (gap !== null) solverOpts.mip_rel_gap = gap;
  for (const item of extraSolverOpts) {
    const k = item.key.trim();
    if (!k) continue;
    solverOpts[k] = parseSolverOptValue(item.value);
  }

  const omKeyInput = document.getElementById('om-api-key').value;
  const omKeyClear = document.getElementById('om-key-clear').checked;
  const mqttPassInput = document.getElementById('mqtt-pass').value;
  const mqttPassClear = document.getElementById('mqtt-pass-clear').checked;

  return {
    weather_enabled: document.getElementById('weather-enabled').checked,
    keep_openmeteo_api_key: !omKeyClear && !omKeyInput,
    keep_mqtt_password: !mqttPassClear && !mqttPassInput,
    config: {
      prediction: {
        latitude: Number(document.getElementById('pred-lat').value),
        longitude: Number(document.getElementById('pred-lon').value),
        horizon: Number(document.getElementById('pred-horizon').value),
        dt_hours: Number(document.getElementById('pred-dt').value),
        electricprice: {
          provider: document.getElementById('ep-provider').value,
          charges_kwh: Number(document.getElementById('ep-charges').value),
          vat_rate: Number(document.getElementById('ep-vat').value),
          cache_ttl_hours: parseOptionalNumber(document.getElementById('ep-ttl').value),
          energycharts: { bidding_zone: document.getElementById('ep-ec-zone').value.trim() },
          epexpredictor: {
            region: document.getElementById('ep-epex-region').value.trim(),
            base_url: document.getElementById('ep-epex-url').value.trim(),
          },
        },
        feedintariff: {
          provider: document.getElementById('fit-provider').value,
          tariff_kwh: Number(document.getElementById('fit-tariff').value),
          cache_ttl_hours: parseOptionalNumber(document.getElementById('fit-ttl').value),
        },
        load: {
          provider: document.getElementById('load-provider').value,
          path: document.getElementById('load-path').value.trim(),
          country: document.getElementById('load-country').value.trim(),
          subdivision: document.getElementById('load-subdiv').value.trim(),
          vacation_percentile: Number(document.getElementById('load-vac-pct').value),
          cache_ttl_hours: parseOptionalNumber(document.getElementById('load-ttl').value),
        },
        pvforecast: {
          provider: document.getElementById('pv-provider').value,
          cache_ttl_hours: parseOptionalNumber(document.getElementById('pv-ttl').value),
          plane: {
            inverter_id: document.getElementById('pv-inv-id').value.trim(),
            peak_kw: Number(document.getElementById('pv-peak').value),
            tilt: Number(document.getElementById('pv-tilt').value),
            azimuth: Number(document.getElementById('pv-azimuth').value),
            loss_pct: Number(document.getElementById('pv-loss').value),
            userhorizon,
          },
          openmeteo: {
            damping_morning: Number(document.getElementById('om-damp-m').value || 0),
            damping_evening: Number(document.getElementById('om-damp-e').value || 0),
            partial_shading: document.getElementById('om-shading').checked,
            weather_model: document.getElementById('om-model').value.trim(),
            api_key: omKeyClear ? '' : omKeyInput,
          },
        },
        weather: {
          provider: document.getElementById('weather-provider').value,
          cache_ttl_hours: parseOptionalNumber(document.getElementById('weather-ttl').value),
        },
      },
      optimization: {
        solver: {
          provider: document.getElementById('solver-provider').value,
          objective: document.getElementById('solver-objective').value,
          solver_opts: solverOpts,
        },
        batteries: batteries.map((b) => ({
          device_id: b.device_id.trim(),
          capacity_wh: Math.round(Number(b.capacity_wh)),
          charging_efficiency: Number(b.charging_efficiency),
          discharging_efficiency: Number(b.discharging_efficiency),
          max_charge_power_w: Number(b.max_charge_power_w),
          max_discharge_power_w: Number(b.max_discharge_power_w),
          initial_soc_percentage: Math.round(Number(b.initial_soc_percentage)),
          min_soc_percentage: editorModelToSoc(b._minSoc),
          max_soc_percentage: editorModelToSoc(b._maxSoc),
          terminal_soc_target_percentage: b.terminal_soc_target_percentage,
          terminal_soc_penalty_eur_per_percentage_point: Number(
            b.terminal_soc_penalty_eur_per_percentage_point || 0,
          ),
        })),
        inverters: inverters.map((inv) => ({
          device_id: inv.device_id.trim(),
          battery_id: inv.battery_id || null,
          has_pv: Boolean(inv.has_pv),
          zero_feed_in: Boolean(inv.zero_feed_in),
          min_ac_output_power_w: Number(inv.min_ac_output_power_w),
          max_ac_output_power_w: Number(inv.max_ac_output_power_w),
          max_ac_charge_power_w: Number(inv.max_ac_charge_power_w),
          dc_to_ac_efficiency: Number(inv.dc_to_ac_efficiency),
          ac_to_dc_efficiency: Number(inv.ac_to_dc_efficiency),
          mode_switch_cost: Number(inv.mode_switch_cost),
          active_inverter_consumption_w: Number(inv.active_inverter_consumption_w),
        })),
      },
      server: {
        timezone: document.getElementById('srv-tz').value.trim(),
        inverter_status_max_age_s: Number(document.getElementById('srv-max-age').value),
        bind_host: document.getElementById('srv-host').value.trim(),
        bind_port: Math.round(Number(document.getElementById('srv-port').value)),
        scheduler: {
          optimization_interval_minutes: Math.round(
            Number(document.getElementById('sched-interval').value),
          ),
          dispatch_buffer_seconds: Number(document.getElementById('sched-buf').value),
          dispatch_buffer_max_seconds: Number(document.getElementById('sched-buf-max').value),
        },
        mqtt: {
          enabled: document.getElementById('mqtt-enabled').checked,
          broker: document.getElementById('mqtt-broker').value.trim(),
          client_id: document.getElementById('mqtt-client-id').value.trim(),
          topic_prefix: document.getElementById('mqtt-prefix').value.trim(),
          username: document.getElementById('mqtt-user').value,
          password: mqttPassClear ? '' : mqttPassInput,
        },
        update: {
          mode: document.getElementById('upd-mode').value,
          branch: document.getElementById('upd-branch').value.trim(),
          remote: document.getElementById('upd-remote').value.trim(),
        },
      },
    },
  };
}

// ── Error Summary & Cross-Field Validation ────────────────────────────────
function clearErrorSummary() {
  const box = document.getElementById('error-summary');
  const list = document.getElementById('error-summary-list');
  box.hidden = true;
  list.replaceChildren();
}

function showErrorSummary(messages) {
  const box = document.getElementById('error-summary');
  const list = document.getElementById('error-summary-list');
  list.replaceChildren();
  for (const m of messages) {
    const li = document.createElement('li');
    li.textContent = m;
    list.append(li);
  }
  box.hidden = false;
  box.focus();
}

function runCustomValidation(payload) {
  const errors = [];
  const sched = payload.config.server.scheduler;
  if (sched.dispatch_buffer_seconds > sched.dispatch_buffer_max_seconds) {
    errors.push(t('val.buffer_order'));
  }

  const batIds = new Set();
  for (const b of payload.config.optimization.batteries) {
    if (batIds.has(b.device_id)) errors.push(t('val.dup_bat', { id: b.device_id }));
    batIds.add(b.device_id);
    if (typeof b.min_soc_percentage === 'object' && !Object.keys(b.min_soc_percentage).length) {
      errors.push(`${b.device_id}: ${t('val.soc_table_empty')}`);
    }
    if (typeof b.max_soc_percentage === 'object' && !Object.keys(b.max_soc_percentage).length) {
      errors.push(`${b.device_id}: ${t('val.soc_table_empty')}`);
    }
    if (
      b.terminal_soc_penalty_eur_per_percentage_point > 0 &&
      b.terminal_soc_target_percentage === null
    ) {
      errors.push(`${b.device_id}: ${t('val.terminal_target_req')}`);
    }
  }

  const invIds = new Set();
  for (const inv of payload.config.optimization.inverters) {
    if (invIds.has(inv.device_id)) errors.push(t('val.dup_inv', { id: inv.device_id }));
    invIds.add(inv.device_id);
    if (inv.battery_id && !batIds.has(inv.battery_id)) {
      errors.push(t('val.unknown_bat', { id: inv.device_id }));
    }
  }
  return errors;
}

// ── Save & Preview ────────────────────────────────────────────────────────
async function onSubmit(ev) {
  ev.preventDefault();
  clearErrorSummary();

  const form = ev.currentTarget;
  // Expand any collapsed <details> containing invalid controls so focus works.
  for (const el of form.querySelectorAll('input, select, textarea')) {
    if (!el.checkValidity()) {
      let node = el.parentElement;
      while (node && node !== form) {
        if (node.tagName === 'DETAILS') node.open = true;
        node = node.parentElement;
      }
    }
  }

  if (!form.checkValidity()) {
    const firstInvalid = form.querySelector(':invalid');
    firstInvalid?.focus();
    form.reportValidity();
    validationSync?.syncAll();
    return;
  }

  const payload = buildPayload();
  const customErrors = runCustomValidation(payload);
  if (customErrors.length) {
    showErrorSummary(customErrors);
    return;
  }

  const saveBtn = document.getElementById('btn-save');
  saveBtn.disabled = true;
  try {
    const res = await fetch('/api/config/full', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({ detail: res.statusText }));
    if (!res.ok) {
      showErrorSummary([data.detail || res.statusText]);
      return;
    }

    populateForm(data);
    const restartBanner = document.getElementById('restart-banner');
    const restartText = document.getElementById('restart-banner-text');
    if (data.restart_required) {
      restartText.textContent = t('cfg.restart_banner', {
        fields: (data.restart_fields || []).join(', '),
      });
      restartBanner.hidden = false;
      showToast(t('cfg.restart_banner', { fields: (data.restart_fields || []).join(', ') }), {
        variant: 'warn',
        persistent: true,
      });
    } else {
      restartBanner.hidden = true;
      showToast(t('cfg.saved'), { variant: 'ok' });
    }
  } catch (e) {
    showErrorSummary([e.message]);
  } finally {
    saveBtn.disabled = false;
  }
}

async function openYamlPreview() {
  clearErrorSummary();
  const payload = buildPayload();
  try {
    const res = await fetch('/api/config/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({ detail: res.statusText }));
    if (!res.ok) {
      showErrorSummary([data.detail || res.statusText]);
      return;
    }
    currentYamlPreview = data.yaml_preview;
    document.getElementById('yaml-code').textContent = currentYamlPreview;
    document.getElementById('yaml-dialog').showModal();
  } catch (e) {
    showErrorSummary([e.message]);
  }
}

function bindSecretToggle(btnId, inputId) {
  const btn = document.getElementById(btnId);
  const input = document.getElementById(inputId);
  if (!btn || !input) return;
  btn.addEventListener('click', () => {
    const show = input.type === 'password';
    input.type = show ? 'text' : 'password';
    btn.setAttribute('aria-pressed', String(show));
    btn.textContent = show ? t('common.hide') : t('common.show');
  });
}

function setupSidebarHighlight() {
  const links = [...document.querySelectorAll('.config-nav-list a')];
  const update = (hash) => {
    const target = hash || '#prediction';
    for (const a of links) {
      if (a.getAttribute('href') === target) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    }
  };
  update(location.hash);
  window.addEventListener('hashchange', () => update(location.hash));
  for (const a of links) {
    a.addEventListener('click', () => update(a.getAttribute('href')));
  }
}

// ── Init ──────────────────────────────────────────────────────────────────
async function init() {
  initLangToggle(document.getElementById('lang-toggle'));
  initThemeToggle(document.getElementById('theme-toggle'));
  initNavbar(document.getElementById('site-header'));
  initDialogFallbacks(document);
  initSwitchFallbacks(document);
  initToggletips(document);
  setupSidebarHighlight();

  const form = document.getElementById('config-form');
  validationSync = initValidationSync(form);

  form.addEventListener('submit', onSubmit);
  form.addEventListener('input', () => {
    markDirty(true);
    syncUpdateButtonState();
  });
  form.addEventListener('change', () => {
    syncConditionalSections();
    markDirty(true);
  });

  document.getElementById('btn-update-now').addEventListener('click', onUpdateNowClick);

  bindSecretToggle('toggle-om-key', 'om-api-key');
  bindSecretToggle('toggle-mqtt-pass', 'mqtt-pass');

  document.getElementById('btn-add-solver-opt').addEventListener('click', () => {
    extraSolverOpts.push({ key: '', value: '' });
    renderSolverExtraOpts();
    markDirty(true);
  });

  document.getElementById('btn-add-battery').addEventListener('click', () => {
    const id = `battery_${batteries.length + 1}`;
    batteries.push({
      device_id: id,
      capacity_wh: 2000,
      charging_efficiency: 0.98,
      discharging_efficiency: 0.98,
      max_charge_power_w: 1000,
      max_discharge_power_w: 800,
      initial_soc_percentage: 50,
      _minSoc: { mode: 'fixed', fixed: 10, rows: [{ temp: 10, soc: 10 }] },
      _maxSoc: { mode: 'fixed', fixed: 100, rows: [{ temp: 10, soc: 100 }] },
      terminal_soc_target_percentage: null,
      terminal_soc_penalty_eur_per_percentage_point: 0.0,
    });
    renderBatteries();
    syncIdReferences();
    markDirty(true);
  });

  document.getElementById('btn-add-inverter').addEventListener('click', () => {
    const id = `inverter_${inverters.length + 1}`;
    inverters.push({
      device_id: id,
      battery_id: batteries[0]?.device_id ?? null,
      has_pv: true,
      zero_feed_in: true,
      min_ac_output_power_w: 0,
      max_ac_output_power_w: 800,
      max_ac_charge_power_w: 1000,
      dc_to_ac_efficiency: 0.96,
      ac_to_dc_efficiency: 0.96,
      mode_switch_cost: 0.005,
      active_inverter_consumption_w: 10,
    });
    renderInverters();
    syncIdReferences();
    markDirty(true);
  });

  document.getElementById('btn-yaml-preview').addEventListener('click', openYamlPreview);

  document.getElementById('btn-yaml-copy').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(currentYamlPreview);
      showToast(t('cfg.copied'), { variant: 'ok' });
    } catch {
      showToast(t('cfg.copy_failed'), { variant: 'err' });
    }
  });

  document.getElementById('btn-yaml-download').addEventListener('click', () => {
    const blob = new Blob([currentYamlPreview], { type: 'text/yaml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'config.yaml';
    a.click();
    URL.revokeObjectURL(url);
  });

  const discardDialog = document.getElementById('discard-dialog');
  document.getElementById('btn-discard').addEventListener('click', () => discardDialog.showModal());
  discardDialog.addEventListener('close', () => {
    const val = discardDialog.returnValue;
    discardDialog.returnValue = '';
    if (val === 'discard' && loadedState) {
      populateForm(loadedState);
    }
  });

  window.addEventListener('beforeunload', (e) => {
    if (isDirty) {
      e.preventDefault();
      e.returnValue = '';
    }
  });

  onLangChange(() => {
    applyTranslations(document);
    syncConditionalSections();
    renderBatteries();
    renderInverters();
    renderSolverExtraOpts();
    markDirty(isDirty);
    const omBtn = document.getElementById('toggle-om-key');
    const mpBtn = document.getElementById('toggle-mqtt-pass');
    if (omBtn) omBtn.textContent = omBtn.getAttribute('aria-pressed') === 'true' ? t('common.hide') : t('common.show');
    if (mpBtn) mpBtn.textContent = mpBtn.getAttribute('aria-pressed') === 'true' ? t('common.hide') : t('common.show');
  });

  try {
    const res = await fetch('/api/config/full');
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || res.statusText);
    }
    populateForm(await res.json());
  } catch (e) {
    showErrorSummary([e.message]);
  }
}

document.addEventListener('DOMContentLoaded', init);
