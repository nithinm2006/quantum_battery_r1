(() => {
  const root = document.getElementById('live-project-data');
  if (!root) return;
  const page = root.dataset.page;
  const status = document.getElementById('live-data-status');
  const content = document.getElementById('live-data-content');
  const esc = v => String(v ?? '—').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v, digits=2) => Number.isFinite(Number(v)) ? Number(v).toFixed(digits) : '—';
  const pct = v => Number.isFinite(Number(v)) ? `${(Number(v)*100).toFixed(1)}%` : '—';
  async function get(url) { const r=await fetch(url); if(!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); }
  function table(rows, columns) {
    if (!Array.isArray(rows) || !rows.length) return '<p class="text-slate-400 py-3">No recorded results available for this section.</p>';
    return `<div class="overflow-x-auto"><table class="w-full text-left text-xs"><thead><tr>${columns.map(c=>`<th class="p-3 border-b border-slate-700 text-cyan-300 uppercase tracking-wider">${esc(c.label)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr class="border-b border-slate-800 hover:bg-slate-800/40">${columns.map(c=>`<td class="p-3">${esc(c.render?c.render(row[c.key],row):row[c.key])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }
  function cards(items) { return `<div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">${items.map(([label,value])=>`<div class="rounded-lg bg-slate-900/70 border border-slate-700 p-4"><div class="text-xs text-slate-400 uppercase tracking-wide">${esc(label)}</div><div class="text-xl font-semibold text-slate-100 mt-2">${esc(value)}</div></div>`).join('')}</div>`; }
  async function load() {
    status.textContent='Loading live data…';
    if(page==='agent-performance') {
      const rows=await get('/api/dashboard/agents');
      content.innerHTML=table(rows,[{key:'agent',label:'Agent'},{key:'average_reward',label:'Average reward',render:v=>fmt(v)},{key:'average_energy_cost',label:'Average energy cost',render:v=>fmt(v)},{key:'average_terminal_soc_success',label:'Terminal SOC success',render:pct},{key:'scenarios_evaluated',label:'Scenarios'}]);
    } else if(page==='experiment-results') {
      const d=await get('/api/dashboard/all'); const s=d.summary||{}; const q=s.quantum_policy||{}; const t=s.training||{};
      content.innerHTML=cards([['Agents evaluated',s.agents_evaluated],['Training iterations',t.iterations_recorded],['Best validation reward',fmt(t.best_validation_reward)],['Quantum terminal SOC success',pct(q.terminal_soc_success)]])+`<h3 class="font-semibold text-slate-100 mt-6 mb-2">Agent experiment results</h3>`+table(d.agent_comparison,[{key:'agent',label:'Agent'},{key:'mean_reward',label:'Mean reward',render:fmt},{key:'terminal_soc_success_rate',label:'Terminal SOC success',render:pct}]);
    } else if(page==='live-battery-monitor') {
      let s; try { s=await get('/api/simulation/state'); } catch (_) { await fetch('/api/simulation/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed:42})}); s=await get('/api/simulation/state'); } const st=s.state||s;
      content.innerHTML=cards([['State of charge',`${fmt(st.soc_percentage)}%`],['Battery energy',`${fmt(st.soc)} / ${fmt(st.capacity)} kWh`],['Electricity price',fmt(st.price)],['Demand',fmt(st.demand)],['Episode step',st.episode_steps??'—'],['Episode reward',fmt(st.episode_reward)]] )+`<div class="flex flex-wrap gap-2 mt-5"><button id="sim-start" class="px-4 py-2 rounded bg-cyan-500 text-slate-950 font-semibold">Start / Reset episode</button><button id="sim-step" class="px-4 py-2 rounded bg-slate-700 text-white">Quantum policy step</button><button id="sim-reset" class="px-4 py-2 rounded bg-slate-700 text-white">Reset</button></div><p id="sim-action-result" class="text-slate-400 mt-3"></p>`;
      document.getElementById('sim-start').onclick=async()=>{await fetch('/api/simulation/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed:42})});await load();};
      document.getElementById('sim-reset').onclick=async()=>{await fetch('/api/simulation/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed:42})});await load();};
      document.getElementById('sim-step').onclick=async()=>{const r=await fetch('/api/simulation/auto-step',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();document.getElementById('sim-action-result').textContent=r.ok?`Action: ${d.action_name||d.action} · Reward: ${fmt(d.reward)} · Probabilities: ${JSON.stringify(d.action_probabilities||{})}`:(d.message||'Simulation step failed');await load();};
    } else if(page==='quantum-rl-analytics') {
      const [training,behavior,ablation,reward]=await Promise.all([get('/api/dashboard/training'),get('/api/dashboard/behavior'),get('/api/dashboard/ablation'),get('/api/dashboard/reward-decomposition')]);
      content.innerHTML='<h3 class="font-semibold text-slate-100 mb-2">Training history</h3>'+table(training,[{key:'iteration',label:'Iteration'},{key:'training_reward',label:'Training reward',render:fmt},{key:'validation_reward',label:'Validation reward',render:fmt},{key:'best_validation_reward',label:'Best validation',render:fmt}])+'<h3 class="font-semibold text-slate-100 mt-6 mb-2">Policy behavior</h3>'+table(behavior,[{key:'action',label:'Action'},{key:'count',label:'Count'},{key:'percentage',label:'Percentage',render:v=>fmt(v)+'%'}])+'<h3 class="font-semibold text-slate-100 mt-6 mb-2">Circuit ablation</h3>'+table(ablation,Object.keys(ablation[0]||{}).slice(0,5).map(k=>({key:k,label:k.replaceAll('_',' ')})))+'<h3 class="font-semibold text-slate-100 mt-6 mb-2">Reward decomposition</h3>'+table(reward,Object.keys(reward[0]||{}).slice(0,5).map(k=>({key:k,label:k.replaceAll('_',' ')})));
    } else if(page==='robustness-analysis') {
      const rows=await get('/api/dashboard/robustness');
      content.innerHTML=table(rows,Object.keys(rows[0]||{}).slice(0,8).map(k=>({key:k,label:k.replaceAll('_',' ')})));
    } else if(page==='system-configuration') {
      const [health,agent]=await Promise.all([get('/api/health'),get('/api/simulation/agent')]);
      content.innerHTML=cards([['Backend status',health.status||'unknown'],['Service message',health.message||'—'],['Active agent',agent.agent||agent.name||'Quantum Policy'],['Weights loaded',agent.weights_loaded?'Yes':'No'],['Trainable parameters',agent.trainable_parameters??'—'],['Weight shape',(agent.weight_shape||[]).join(' × ')||'—']])+`<p class="text-slate-400 mt-4">This view reports the active backend and model status. Training hyperparameters remain sourced from the project's configuration files; this page does not modify them.</p>`;
    }
    status.textContent='Live API data connected';
  }
  load().catch(err=>{status.textContent='API unavailable';content.innerHTML=`<p class="text-rose-300">Could not load live project data: ${esc(err.message)}. Start the Flask server and refresh.</p>`;});
})();
