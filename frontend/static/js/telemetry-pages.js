/* Live data layer for the six secondary Quantum Battery RL dashboard pages.
 * Keeps the Stitch page markup intact and renders API-backed content in the
 * dedicated #live-data-content section.
 */
(() => {
  'use strict';

  const root = document.getElementById('live-project-data');
  if (!root) return;

  const page = root.dataset.page;
  const status = document.getElementById('live-data-status');
  const content = document.getElementById('live-data-content');
  if (!status || !content) return;

  const esc = value => String(value ?? '—').replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[char]);

  const numeric = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
  const fmt = (value, digits = 2) => numeric(value) ? Number(value).toFixed(digits) : '—';
  const pct = value => numeric(value)
    ? `${(Math.abs(Number(value)) <= 1 ? Number(value) * 100 : Number(value)).toFixed(1)}%`
    : '—';

  let loading = false;
  let refreshButton;

  function setStatus(message, state = 'info') {
    status.textContent = message;
    const classes = {
      info: 'text-cyan-300',
      success: 'text-emerald-300',
      warning: 'text-amber-300',
      error: 'text-rose-300'
    };
    status.className = `text-xs ${classes[state] || classes.info}`;
  }

  function ensureRefreshButton() {
    if (refreshButton) return;
    refreshButton = document.createElement('button');
    refreshButton.type = 'button';
    refreshButton.textContent = 'Refresh data';
    refreshButton.className = 'text-xs rounded-md border border-slate-600 px-3 py-2 text-slate-200 hover:border-cyan-400 hover:text-cyan-200 disabled:opacity-50';
    refreshButton.addEventListener('click', () => load());
    status.parentElement.appendChild(refreshButton);
  }

  async function getJson(url, options = {}) {
    const response = await fetch(url, {
      headers: { 'Accept': 'application/json', ...(options.body ? { 'Content-Type': 'application/json' } : {}) },
      ...options
    });
    let payload;
    try {
      payload = await response.json();
    } catch (_) {
      throw new Error(`${url} returned an invalid response (HTTP ${response.status}).`);
    }
    if (!response.ok) {
      throw new Error(payload?.message || payload?.error || `${url} failed (HTTP ${response.status}).`);
    }
    return payload;
  }

  function table(rows, columns) {
    if (!Array.isArray(rows) || rows.length === 0) {
      return '<p class="py-3 text-slate-400">No recorded results are available for this section yet.</p>';
    }
    const headings = columns.map(column =>
      `<th scope="col" class="p-3 border-b border-slate-700 text-cyan-300 uppercase tracking-wider">${esc(column.label)}</th>`
    ).join('');
    const body = rows.map(row => `<tr class="border-b border-slate-800 hover:bg-slate-800/40">${columns.map(column => {
      const raw = row?.[column.key];
      const value = column.render ? column.render(raw, row) : raw;
      return `<td class="p-3">${esc(value)}</td>`;
    }).join('')}</tr>`).join('');
    return `<div class="overflow-x-auto"><table class="w-full text-left text-xs"><thead><tr>${headings}</tr></thead><tbody>${body}</tbody></table></div>`;
  }

  function columnsFrom(rows, limit = 8) {
    const first = Array.isArray(rows) ? rows.find(row => row && typeof row === 'object') : null;
    return first ? Object.keys(first).slice(0, limit).map(key => ({
      key,
      label: key.replaceAll('_', ' ').replace(/\b\w/g, letter => letter.toUpperCase())
    })) : [];
  }

  function cards(items) {
    return `<div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">${items.map(([label, value]) =>
      `<div class="rounded-lg bg-slate-900/70 border border-slate-700 p-4"><div class="text-xs text-slate-400 uppercase tracking-wide">${esc(label)}</div><div class="text-xl font-semibold text-slate-100 mt-2">${esc(value)}</div></div>`
    ).join('')}</div>`;
  }

  function section(title, rows, columns) {
    return `<section class="mt-6"><h3 class="font-semibold text-slate-100 mb-2">${esc(title)}</h3>${table(rows, columns)}</section>`;
  }

  async function loadAgentPerformance() {
    const rows = await getJson('/api/dashboard/agents');
    content.innerHTML = table(rows, [
      { key: 'agent', label: 'Agent' },
      { key: 'average_reward', label: 'Average reward', render: value => fmt(value) },
      { key: 'average_energy_cost', label: 'Average energy cost', render: value => fmt(value) },
      { key: 'average_terminal_soc_success', label: 'Terminal SOC success', render: pct },
      { key: 'scenarios_evaluated', label: 'Scenarios' }
    ]);
  }

  async function loadExperimentResults() {
    const data = await getJson('/api/dashboard/all');
    const summary = data.summary || {};
    const quantum = summary.quantum_policy || {};
    const training = summary.training || {};
    content.innerHTML = cards([
      ['Agents evaluated', summary.agents_evaluated ?? '—'],
      ['Training iterations', training.iterations_recorded ?? '—'],
      ['Best validation reward', fmt(training.best_validation_reward)],
      ['Quantum terminal SOC success', pct(quantum.terminal_soc_success)]
    ]) + section('Agent experiment results', data.agent_comparison || [], [
      { key: 'agent', label: 'Agent' },
      { key: 'mean_reward', label: 'Mean reward', render: fmt },
      { key: 'terminal_soc_success_rate', label: 'Terminal SOC success', render: pct }
    ]);
  }

  async function postJson(url, body = {}) {
    return getJson(url, { method: 'POST', body: JSON.stringify(body) });
  }

  async function loadSimulationState() {
    try {
      return await getJson('/api/simulation/state');
    } catch (error) {
      if (!/No active simulation|Start a simulation first/i.test(error.message)) throw error;
      return postJson('/api/simulation/start', { seed: 42 });
    }
  }

  async function loadLiveBatteryMonitor() {
    const payload = await loadSimulationState();
    const state = payload.state || payload;
    const finished = Boolean(state.is_finished);
    content.innerHTML = cards([
      ['State of charge', `${fmt(state.soc_percentage)}%`],
      ['Battery energy', `${fmt(state.soc)} / ${fmt(state.capacity)} kWh`],
      ['Electricity price', fmt(state.price)],
      ['Demand', fmt(state.demand)],
      ['Episode step', state.episode_steps ?? '—'],
      ['Episode reward', fmt(state.episode_reward)]
    ]) + `<div class="mt-5 flex flex-wrap gap-2">
      <button id="sim-start" type="button" class="rounded bg-cyan-500 px-4 py-2 font-semibold text-slate-950">Start new episode</button>
      <button id="sim-step" type="button" ${finished ? 'disabled' : ''} class="rounded bg-slate-700 px-4 py-2 text-white disabled:opacity-40">Quantum policy step</button>
      <button id="sim-reset" type="button" class="rounded bg-slate-700 px-4 py-2 text-white">Reset episode</button>
    </div><p id="sim-action-result" class="mt-3 text-sm text-slate-400" role="status" aria-live="polite">${finished ? 'Episode finished. Start or reset to continue.' : 'Simulation state loaded.'}</p>`;

    const startButton = document.getElementById('sim-start');
    const stepButton = document.getElementById('sim-step');
    const resetButton = document.getElementById('sim-reset');
    const result = document.getElementById('sim-action-result');
    const buttons = [startButton, stepButton, resetButton];

    async function runAction(button, action, successMessage) {
      buttons.forEach(item => { item.disabled = true; });
      result.textContent = 'Sending request…';
      try {
        const response = await action();
        const message = successMessage(response);
        await loadLiveBatteryMonitor();
        const refreshedResult = document.getElementById('sim-action-result');
        if (refreshedResult) refreshedResult.textContent = message;
      } catch (error) {
        result.textContent = `Action failed: ${error.message}`;
        result.className = 'mt-3 text-sm text-rose-300';
        buttons.forEach(item => { item.disabled = false; });
      }
    }

    startButton.addEventListener('click', () => runAction(
      startButton,
      () => postJson('/api/simulation/start', { seed: 42 }),
      () => 'A new episode has started.'
    ));
    resetButton.addEventListener('click', () => runAction(
      resetButton,
      () => postJson('/api/simulation/reset', { seed: 42 }),
      () => 'Episode reset successfully.'
    ));
    stepButton.addEventListener('click', () => runAction(
      stepButton,
      () => postJson('/api/simulation/auto-step'),
      response => `Action: ${response.action_name || response.action} · Reward: ${fmt(response.reward)} · Probabilities: ${JSON.stringify(response.action_probabilities || {})}`
    ));
  }

  async function loadQuantumAnalytics() {
    const endpoints = [
      ['Training history', '/api/dashboard/training'],
      ['Policy behavior', '/api/dashboard/behavior'],
      ['Circuit ablation', '/api/dashboard/ablation'],
      ['Reward decomposition', '/api/dashboard/reward-decomposition']
    ];
    const results = await Promise.allSettled(endpoints.map(([, url]) => getJson(url)));
    const rendered = results.map((result, index) => {
      const [title] = endpoints[index];
      if (result.status === 'rejected') {
        return `<section class="mt-6"><h3 class="font-semibold text-slate-100 mb-2">${esc(title)}</h3><p class="text-amber-300 text-sm">Could not load this dataset: ${esc(result.reason.message)}</p></section>`;
      }
      const rows = result.value;
      let cols;
      if (index === 0) cols = [
        { key: 'iteration', label: 'Iteration' },
        { key: 'training_reward', label: 'Training reward', render: fmt },
        { key: 'validation_reward', label: 'Validation reward', render: fmt },
        { key: 'best_validation_reward', label: 'Best validation', render: fmt }
      ];
      else if (index === 1) cols = [
        { key: 'action', label: 'Action' },
        { key: 'count', label: 'Count' },
        { key: 'percentage', label: 'Percentage', render: value => `${fmt(value, 1)}%` }
      ];
      else cols = columnsFrom(rows, 8);
      return section(title, rows, cols);
    });
    content.innerHTML = rendered.join('');
  }

  async function loadRobustness() {
    const rows = await getJson('/api/dashboard/robustness');
    content.innerHTML = table(rows, columnsFrom(rows, 8));
  }

  async function loadSystemConfiguration() {
    const [healthResult, agentResult] = await Promise.allSettled([
      getJson('/api/health'), getJson('/api/simulation/agent')
    ]);
    const health = healthResult.status === 'fulfilled' ? healthResult.value : {};
    const agent = agentResult.status === 'fulfilled' ? agentResult.value : {};
    const modelStatus = agentResult.status === 'fulfilled'
      ? (agent.weights_loaded ? 'Yes' : 'No')
      : 'Unavailable';
    content.innerHTML = cards([
      ['Backend status', health.status || 'Unavailable'],
      ['Service message', health.message || (healthResult.status === 'rejected' ? healthResult.reason.message : '—')],
      ['Active agent', agent.agent || 'Quantum Policy'],
      ['Weights loaded', modelStatus],
      ['Trainable parameters', agent.trainable_parameters ?? '—'],
      ['Weight shape', (agent.weight_shape || []).join(' × ') || '—']
    ]) + `<p class="mt-4 text-slate-400">This view reports the active backend and model status. Training hyperparameters remain sourced from the project's configuration files; this page does not modify them.</p>`;
    if (agentResult.status === 'rejected') {
      content.innerHTML += `<p class="mt-2 text-amber-300 text-sm">Model status unavailable: ${esc(agentResult.reason.message)}</p>`;
    }
  }

  async function load() {
    if (loading) return;
    loading = true;
    ensureRefreshButton();
    if (refreshButton) refreshButton.disabled = true;
    setStatus('Loading live data…', 'info');
    try {
      const loaders = {
        'agent-performance': loadAgentPerformance,
        'experiment-results': loadExperimentResults,
        'live-battery-monitor': loadLiveBatteryMonitor,
        'quantum-rl-analytics': loadQuantumAnalytics,
        'robustness-analysis': loadRobustness,
        'system-configuration': loadSystemConfiguration
      };
      if (!loaders[page]) throw new Error(`Unknown dashboard page: ${page || 'not specified'}`);
      await loaders[page]();
      setStatus(`Live API data connected · ${new Date().toLocaleTimeString()}`, 'success');
    } catch (error) {
      content.innerHTML = `<div class="rounded-lg border border-rose-500/30 bg-rose-950/20 p-4 text-rose-200"><p class="font-semibold">Could not load live project data</p><p class="mt-1 text-sm">${esc(error.message)}</p><p class="mt-2 text-xs text-rose-200/70">Check that the Flask server is running and the required result files are present, then refresh.</p></div>`;
      setStatus('API unavailable', 'error');
    } finally {
      loading = false;
      if (refreshButton) refreshButton.disabled = false;
    }
  }

  load();
})();
