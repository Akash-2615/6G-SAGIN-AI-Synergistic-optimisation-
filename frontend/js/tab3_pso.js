// ══════════════════════════════════════════════════════════════════════════════
// TAB 3 — PSO LINK OPTIMIZER  v5.0
// Features: Live 3D swarm (background poll), adaptive countdown, progress bar,
//           auto-tune sliders, per-slider tooltips, timing display
// ══════════════════════════════════════════════════════════════════════════════

let psoRunning       = false;
let psoAutoRunEnabled = true;
let psoLivePoller    = null;   // setInterval for /live-state polling
let psoTimerInterval = null;   // setInterval for the visual countdown tick
let psoCountdownSec  = 60;
let psoTotalSec      = 60;
let psoCycleStartTs  = Date.now();  // when current cycle started (ms)
let psoLastRunMs     = 3600;        // measured duration of last user PSO run (ms)
let psoUserRunStart  = 0;           // timestamp when user clicked Run PSO
let swarm3DLoop      = null;        // real-time 3D animation interval (150ms)
let lastSwarmBest    = 30.0;        // all-time best to pass into real-time loop
let lastGbestXY      = { x: 0.5, y: 0.5 };
let lastSwarmRawData = null;        // holds latest real data from backend

// ── Real-time 3D animation loop (150ms = ~6.7fps) ─────────────────────────
function startRealtime3D() {
  if (swarm3DLoop) return;
  swarm3DLoop = setInterval(() => {
    // If we have actual real network performance data from the backend poller,
    // we use it. We do NOT generate random particles.
    // Re-triggering drawSwarmState every 150ms animates the satellite movement smoothly.
    if (lastSwarmRawData && lastSwarmRawData.particles_x && lastSwarmRawData.particles_x.length > 0) {
      drawSwarmState(lastSwarmRawData);
    } else {
      // If we don't have real data yet, draw the idle empty swarm.
      drawEmptySwarm();
    }
  }, 150);
}


function stopRealtime3D() {
  if (swarm3DLoop) { clearInterval(swarm3DLoop); swarm3DLoop = null; }
}


// Background-mode chart state (updated by poller)
let bgGbestHistory   = [];
let bgMeanHistory    = [];

// ─── CN2 lookup ──────────────────────────────────────────────────────────────
const CN2_VALS = [1e-17,5e-16,1e-15,5e-15,1e-14,5e-14,1e-13,5e-13,1e-12,1e-11];

// ─── Tooltip definitions ─────────────────────────────────────────────────────
const SLIDER_INFO = {
  cn2: {
    title: 'Atmospheric Turbulence (Cn²)',
    desc: `Refractive-index structure parameter — measures how strongly optical turbulence scatters and bends the FSO beam.

• 1e-17 m⁻²/³ — Near-vacuum / high altitude. Minimal wavefront distortion.
• 1e-14 m⁻²/³ — Typical ground-level daytime. Mild beam wander (~1-2 cm).
• 1e-11 m⁻²/³ — Severe storm / heat shimmer. Beam almost unusable without correction.

PSO compensates by: narrowing beam divergence, increasing Tx power & applying pointing corrections.`
  },
  fog: {
    title: 'Fog / Rain Attenuation (dB/km)',
    desc: `Signal power absorbed by the atmosphere per kilometre of optical path.
Each dB/km of fog reduces the link budget by that many dB per km of range.

• 0.1 dB/km — Clear air. Reference condition, negligible loss.
• 4.0 dB/km — Light/moderate fog. PSO Tx-power boost required.
• 15+ dB/km — Dense fog / heavy rain. Link may fall below sensitivity.
• 40 dB/km  — Extreme attenuation. PSO explores max-power / diversity strategies.

The PSO maximises the link margin by increasing Tx power and narrowing beam width to reduce geometrical spreading loss.`
  },
  pe: {
    title: 'Pointing Error (μrad)',
    desc: `Mechanical angular misalignment between the satellite FSO transmitter and the ground receiver aperture.
Even tiny angular errors cause enormous beam misses at LEO distances.

• 1 μrad  ≈ 0.55 m miss at 550 km altitude  — negligible loss
• 10 μrad ≈ 5.5 m miss — moderate jitter loss (~3 dB)
• 30 μrad ≈ 16 m miss — severe degradation (~10 dB)
• 50 μrad ≈ 27 m miss — near-complete beam miss → link failure

PSO solves a 4D search space [X offset, Y offset, Tx power, beam divergence] to minimise this loss.`
  },
  parts: {
    title: 'Swarm Size (N Particles)',
    desc: `Number of independent search agents exploring the 4D solution space simultaneously.
Larger swarms cover more ground but cost more compute time.

• 10 particles — Fastest convergence (< 1 s) but high risk of local optima traps.
• 40 particles — Standard academic benchmark (IEEE 802.11ad papers).
• 60 particles — Recommended for heavy fog or severe turbulence conditions.
• 80 particles — Exhaustive search; ~8× slower but most robust for extreme scenarios.

Rule of thumb: scale up particles proportionally to the fog severity.`
  },
  tw: {
    title: 'Time Window (steps)',
    desc: `The length of the predictive horizon.
Higher values force the CNN-Transformer to analyze longer historical sequences to predict the future traffic shape. 

A wider window gives the AI better mathematical perspective on long-term trends but requires exponentially more computational power in the attention heads.`
  },
  burst: {
    title: 'Traffic Burstiness',
    desc: `Simulates sporadic, high-density surges in user data demand (e.g., thousands of users suddenly opening 4K streams).
    
• 0.1 — Smooth, perfectly predictable data flows (easy for 5G legacy LSTMs).
• 1.0 — Wild, aggressive traffic spikes. Traditional models will fail, highlighting the necessity of 6G Transformer architectures.`
  },
  mob: {
    title: 'User Mobility Speed',
    desc: `The simulated physical speed of User Equipment (UEs) moving across the topological Earth.

High mobility means users are rapidly driving through satellite beam footprints. The algorithm must successfully predict drop-out zones and trigger proactive beam-handoffs before the connection drops.`
  },
  noise: {
    title: 'Signal Noise (RF Interference)',
    desc: `The mathematical volume of Gaussian atmospheric scattering, background radiation, and device RF interference injected into the simulation.
    
High noise masks the true underlying traffic curves, actively challenging the CNN-Transformer to differentiate between real data spikes and useless static.`
  }
};

// ═══ Tooltip ═════════════════════════════════════════════════════════════════
function showSliderTooltip(id) {
  const info = SLIDER_INFO[id];
  if (!info) return;
  const tip = document.getElementById('pso-tooltip');
  if (!tip) return;
  tip.querySelector('.tip-title').textContent = info.title;
  tip.querySelector('.tip-desc').textContent  = info.desc;
  tip.style.opacity = '1';
  tip.style.pointerEvents = 'auto';
}
function hideSliderTooltip() {
  const tip = document.getElementById('pso-tooltip');
  if (tip) { tip.style.opacity = '0'; tip.style.pointerEvents = 'none'; }
}

// ═══ Countdown Ring ══════════════════════════════════════════════════════════
function startPSOCountdown(secondsRemaining, totalSeconds) {
  psoCountdownSec = secondsRemaining;
  psoTotalSec     = totalSeconds || 60;
  if (psoTimerInterval) clearInterval(psoTimerInterval);

  psoTimerInterval = setInterval(() => {
    if (psoRunning) {
      updateCountdownUI(psoCountdownSec, psoTotalSec, true);
      return;
    }
    psoCountdownSec = Math.max(0, psoCountdownSec - 1);
    updateCountdownUI(psoCountdownSec, psoTotalSec, false);
    if (psoCountdownSec <= 0 && psoAutoRunEnabled && !psoRunning) {
      syncLiveConditions();
      psoCountdownSec = psoTotalSec;
    }
  }, 1000);
}

function updateCountdownUI(sec, total, isLive) {
  const ring     = document.getElementById('pso-timer-ring');
  const label    = document.getElementById('pso-timer-label');
  const sublabel = document.getElementById('pso-timer-sublabel');
  if (!ring || !label) return;

  const pct        = isLive ? 1.0 : (sec / total);
  const circumference = 2 * Math.PI * 28;
  ring.style.strokeDashoffset = (circumference * (1 - pct)).toFixed(1);

  if (isLive) {
    ring.style.stroke  = '#00ff9d';
    label.textContent  = 'LIVE';
    label.style.color  = '#00ff9d';
    if (sublabel) sublabel.textContent = 'PSO RUNNING';
  } else if (sec <= 5) {
    ring.style.stroke  = '#ff4757';
    label.textContent  = Math.ceil(sec) + 's';
    label.style.color  = '#ff4757';
    if (sublabel) sublabel.textContent = 'LAUNCHING…';
  } else if (sec <= 15) {
    ring.style.stroke  = '#ffb700';
    label.textContent  = Math.ceil(sec) + 's';
    label.style.color  = '#ffb700';
    if (sublabel) sublabel.textContent = 'STARTING SOON';
  } else {
    ring.style.stroke  = '#00d4ff';
    label.textContent  = Math.ceil(sec) + 's';
    label.style.color  = '#00d4ff';
    if (sublabel) sublabel.textContent = 'NEXT AUTO-RUN';
  }
}

// ═══ Progress Bar ════════════════════════════════════════════════════════════
function updateProgressBar(iter, total, isComplete, elapsedMs) {
  const bar    = document.getElementById('pso-progress-bar');
  const label  = document.getElementById('pso-progress-label');
  const timing = document.getElementById('pso-timing-label');
  const wrap   = document.getElementById('pso-progress-wrap');
  if (!bar || !wrap) return;

  wrap.style.display = 'block';
  const pct = Math.min(100, Math.round((iter / total) * 100));

  if (isComplete) {
    bar.style.width      = '100%';
    bar.style.background = 'linear-gradient(90deg,#00ff9d,#00d4ff)';
    if (label) {
      label.textContent = `✓ Completed — ${iter} iterations`;
      label.style.color = '#00ff9d';
    }
    if (timing && elapsedMs) {
      timing.textContent = `Ran in ${(elapsedMs / 1000).toFixed(1)}s`;
    }
  } else {
    bar.style.width      = pct + '%';
    bar.style.background = 'linear-gradient(90deg,#00d4ff,#a855f7)';
    if (label) {
      label.textContent = `Running PSO… ${pct}% (iter ${iter}/${total})`;
      label.style.color = '#00d4ff';
    }
    if (timing && elapsedMs) {
      const remaining = total > 0 && iter > 0
        ? ((elapsedMs / iter) * (total - iter) / 1000).toFixed(1)
        : '—';
      timing.textContent = `~${remaining}s remaining`;
    }
  }
}

function hideProgressBar() {
  const wrap = document.getElementById('pso-progress-wrap');
  if (wrap) {
    setTimeout(() => { wrap.style.display = 'none'; }, 4000);
  }
}

// ═══ Auto-Tune Sliders ═══════════════════════════════════════════════════════
function autoTuneSliders(fog, cn2Idx, conditionLabel) {
  const cn2Slider = Math.round(1 + (cn2Idx / 4) * 9);
  let particles = 40;
  if (fog > 10) particles = 70;
  else if (fog > 6) particles = 55;
  else if (fog > 3) particles = 40;
  else particles = 25;
  const pe = Math.max(1, Math.min(50, Math.round(5 + cn2Idx * 4)));

  document.getElementById('s-fog').value   = Math.min(40, +fog.toFixed(1));
  document.getElementById('s-cn2').value   = cn2Slider;
  document.getElementById('s-pe').value    = pe;
  document.getElementById('s-parts').value = particles;
  updatePSOParams();

  const badge = document.getElementById('pso-autotune-badge');
  if (badge) {
    badge.textContent    = `⚡ Auto-Tuned: ${conditionLabel}`;
    badge.style.color    = '#00d4ff';
    badge.style.borderColor = 'rgba(0,212,255,0.4)';
    badge.style.opacity  = '1';
    setTimeout(() => {
      badge.style.color = '#ffb700';
      badge.style.borderColor = 'rgba(255,183,0,0.2)';
      badge.style.opacity = '0.7';
    }, 2500);
  }
}

async function syncLiveConditions() {
  try {
    const res  = await fetch(`${API_BASE}/pso/live-state`);
    const data = await res.json();
    autoTuneSliders(data.fog || 1.5, data.cn2_idx || 1, data.condition_label || 'Auto');
  } catch(e) {}
}

// ═══ Live Background Poller (800 ms heartbeat) ════════════════════════════════
function startLivePSOPoller() {
  if (psoLivePoller) clearInterval(psoLivePoller);

  psoLivePoller = setInterval(async () => {
    if (psoRunning) return;

    try {
      const res  = await fetch(`${API_BASE}/pso/live-state`);
      const data = await res.json();

      // ── Sync countdown from backend elapsed time ─────────────────────────
      psoCountdownSec = data.seconds_remaining ?? psoCountdownSec;
      psoTotalSec     = data.cycle_seconds      ?? 30;

      // ── Bg cycle progress bar ─────────────────────────────────────────────
      updateProgressBar(
        data.loop_counter,
        data.cycle_steps || 60,
        false,
        (data.elapsed_this_cycle || 0) * 1000
      );

      // ── Convergence chart ─────────────────────────────────────────────────
      if (data.gbest_history && data.gbest_history.length > 0) {
        bgGbestHistory = data.gbest_history;
        bgMeanHistory  = data.mean_history || [];
        updateBgConvergenceChart(bgGbestHistory, bgMeanHistory, data.baseline);
      }
      // ── FSO gauge: show LIVE per-step value so it oscillates dynamically ──
      // Use last point from gbest_history (current step's best) not the frozen all-time best.
      const liveStep = (data.gbest_history && data.gbest_history.length > 0)
          ? data.gbest_history[data.gbest_history.length - 1]
          : (data.gbest_now || data.fso_margin || 30.0);
      if (liveStep > 0.5) updateFSOGauge(liveStep);

      // ── Algo compare: Sync with the LIVE step so it dynamically grows in real-time ──
      const liveCycleBest = (data.gbest_history && data.gbest_history.length > 0)
          ? Math.max(...data.gbest_history)
          : (data.gbest_now || data.fso_margin || 30.0);
          
      // Use liveStep for the bar chart so it visually climbs alongside the gauge
      drawAlgoCompare({ gbest_fit: liveStep, baseline: data.baseline || 20.0 });
      // updateWeatherBarLive removed — weather chart was deleted

      // ── Always sync sliders to backend weather ────────────────────────
      autoTuneSliders(data.fog, data.cn2_idx, data.condition_label);

      // ── 3D swarm: feed real data to 150ms rendering loop ──
      lastSwarmBest = liveStep;
      lastGbestXY   = { x: data.gbest_x || 0.5, y: data.gbest_y || 0.5 };

      if (data.particles_x && data.particles_x.length > 0) {
        lastSwarmRawData = {
          particles_x: data.particles_x,
          particles_y: data.particles_y,
          fits:        data.fits,
          gbest_fit:   liveStep,
          gbest_x:     data.gbest_x,
          gbest_y:     data.gbest_y,
        };
      } else {
        lastSwarmRawData = null;
      }
      
      // Always ensure the rendering loop is running so satellite moves smoothly
      startRealtime3D();

      // ── Condition badge ───────────────────────────────────────────────────
      const badge = document.getElementById('pso-autotune-badge');
      if (badge) {
        badge.textContent = `🌍 ${data.condition_label || 'Monitoring'} · Fog ${(data.fog||0).toFixed(1)} dB/km`;
      }

    } catch(e) { /* server restarting */ }
  }, 900);
}

// Chart update for background convergence (no pso run active)
function updateBgConvergenceChart(gBest, mean, baseline) {
  const xArr = Array.from({length: gBest.length}, (_, i) => i);
  const lastGbest = gBest.length > 0 ? gBest[gBest.length - 1] : 30;
  Plotly.react('psoConv', [
    { x: xArr, y: gBest, name: 'BG Optimal (auto)',
      line: {color: '#00d4ff', width: 2}, type: 'scatter',
      fill: 'tozeroy', fillcolor: 'rgba(0,212,255,0.04)' },
  ], {
    ...darkLayout(),
    yaxis: {...darkLayout().yaxis, title: {text: 'Link Margin (dB)'},
      autorange: true, zeroline: true, zerolinecolor: 'rgba(255,255,255,0.1)'},
    xaxis: {...darkLayout().xaxis, title: {text: 'Convergence Steps'}, range: [0, 300]},
    margin: {l: 50, r: 16, t: 24, b: 46},
    title: {
      text: '<span style="font-size:11px;color:#64748b;">● BACKGROUND PSO — LIVE</span>',
      x: 0.01, font: {size: 11}
    },
    shapes: [
      {type:'line', xref:'paper', yref:'y', x0:0, x1:1, y0:10, y1:10,
        line:{color:'rgba(0,212,255,0.3)', width:1, dash:'dash'}},
      {type:'line', xref:'paper', yref:'y', x0:0, x1:1, y0:30, y1:30,
        line:{color:'rgba(0,255,157,0.5)', width:1.5, dash:'dash'}},
    ],
    annotations: [
      {x:0.97, y:10, xref:'paper', yref:'y', text:'✅ Good', showarrow:false, font:{color:'#00d4ff', size:9}},
      {x:0.97, y:30, xref:'paper', yref:'y', text:'🚀 Excellent', showarrow:false, font:{color:'#00ff9d', size:9}},
    ]
  }, cfg);

  // Update stat labels
  if (gBest.length > 0) {
    const last = gBest[gBest.length - 1];
    document.getElementById('pso-iters').textContent = gBest.length;
    document.getElementById('pso-best').textContent  = last.toFixed(2) + ' dB';
    const gain = last - 20.0;  // gain vs positive APD baseline (+20 dB)
    document.getElementById('pso-gain').textContent = (gain >= 0 ? '+' : '') + gain.toFixed(2) + ' dB';
  }
}

// ═══ updatePSOParams ══════════════════════════════════════════════════════════
function updatePSOParams() {
  const cn2_v   = document.getElementById('s-cn2').value;
  const fog_v   = document.getElementById('s-fog').value;
  const pe_v    = document.getElementById('s-pe').value;
  const parts_v = document.getElementById('s-parts').value;

  const idx = Math.round((cn2_v - 1) / 9 * (CN2_VALS.length - 1));
  document.getElementById('v-cn2').textContent   = CN2_VALS[idx].toExponential(0);
  document.getElementById('v-fog').textContent   = (+fog_v).toFixed(1);
  document.getElementById('v-pe').textContent    = pe_v;
  document.getElementById('v-parts').textContent = parts_v;

  const fog      = +fog_v;
  const pe       = +pe_v;
  // Sliders mapped, UI charts are now exclusively driven by backend telemetry
  
  // Real-time synchronization: Push slider values dynamically to the background Python loop
  fetch(`${API_BASE}/pso/settings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ 
      fog: fog, 
      pe: pe, 
      cn2: +cn2_v, 
      particles: +parts_v 
    })
  }).catch(e => console.warn('PSO settings live sync failed:', e));
}

// ═══ initTab3 ════════════════════════════════════════════════════════════════
function initTab3() {
  updatePSOParams();
  drawEmptySwarm();     // ← immediately render the 3D axes, satellite & ground station
  startLivePSOPoller();

  fetch(`${API_BASE}/pso/live-state`)
    .then(r => r.json())
    .then(data => {
      // Cycle is now ~30s (60 steps × 0.5s sleep)
      startPSOCountdown(data.seconds_remaining ?? 30, data.cycle_seconds ?? 30);
      if (data.fog) autoTuneSliders(data.fog, data.cn2_idx || 1, data.condition_label || 'Live');
    })
    .catch(() => startPSOCountdown(30, 30));
}

// ═══ resetPSO ════════════════════════════════════════════════════════════════
function resetPSO() {
  psoRunning = false;
  document.getElementById('pso-iters').textContent = '0';
  document.getElementById('pso-best').textContent  = '—';
  document.getElementById('pso-gain').textContent  = '—';

  Plotly.react('psoConv',
    [{x:[], y:[], name:'Global Best',  line:{color:'#00d4ff', width:2}, type:'scatter'}],
    { ...darkLayout(),
      yaxis: {...darkLayout().yaxis, title:{text:'Link Margin (dB)'},
        autorange: true, zeroline: true, zerolinecolor: 'rgba(255,255,255,0.1)'},
      xaxis: {...darkLayout().xaxis, title:{text:'BG Iteration (step)'}, range:[0, 60]},
      margin: {l:50, r:16, t:16, b:46},
      shapes: [
        {type:'line', xref:'paper', yref:'y', x0:0, x1:1, y0:10, y1:10,
          line:{color:'rgba(0,212,255,0.3)', width:1, dash:'dash'}},
        {type:'line', xref:'paper', yref:'y', x0:0, x1:1, y0:30, y1:30,
          line:{color:'rgba(0,255,157,0.45)', width:1.5, dash:'dash'}}
      ],
      annotations: [
        {x:0.97, y:10, xref:'paper', yref:'y', text:'✅ Good', showarrow:false, font:{color:'#00d4ff', size:9}},
        {x:0.97, y:30, xref:'paper', yref:'y', text:'🚀 Excellent', showarrow:false, font:{color:'#00ff9d', size:9}},
      ]
    }, cfg);

  // Reset 3D
  Plotly.react('psoSwarm', [{type:'scatter3d', x:[0], y:[0], z:[0], mode:'markers',
    marker:{opacity:0}}], {
    ...darkLayout(),
    scene:{bgcolor:'rgba(0,0,0,0)', aspectmode:'manual', aspectratio:{x:1,y:1,z:1},
      xaxis:{title:'X (km)', range:[-60,60], gridcolor:'rgba(255,255,255,0.06)'},
      yaxis:{title:'Y (km)', range:[-60,60], gridcolor:'rgba(255,255,255,0.06)'},
      zaxis:{title:'Alt (km)', range:[0,600],  gridcolor:'rgba(255,255,255,0.06)'},
      camera:{eye:{x:1.6, y:1.6, z:0.6}}},
    margin:{l:16, r:16, t:16, b:24}
  }, {responsive:true, displayModeBar:true, scrollZoom:true});
}

// ═══ runPSO (user-triggered) ══════════════════════════════════════════════════
async function runPSO() {
  if (psoRunning) return;
  psoRunning = true;
  psoUserRunStart = Date.now();

  const btn = document.getElementById('btn-pso');
  if (btn) { btn.textContent = '⏳ Running…'; btn.disabled = true; }

  const fog        = +document.getElementById('s-fog').value;
  const pe         = +document.getElementById('s-pe').value;
  const cn2        = +document.getElementById('s-cn2').value;
  const n_particles = +document.getElementById('s-parts').value;
  const TOTAL_ITERS = 60;

  // Reset chart for fresh user run
  Plotly.react('psoConv',
    [{x:[], y:[], name:'Global Best', line:{color:'#00d4ff', width:2}, type:'scatter',
      fill:'tozeroy', fillcolor:'rgba(0,212,255,0.05)'},
     {x:[], y:[], name:'Swarm Mean', line:{color:'#ffb700', width:1.5, dash:'dot'}, type:'scatter'}],
    { ...darkLayout(),
      yaxis: {...darkLayout().yaxis, title:{text:'Link Margin (dB)'},
        autorange: true, zeroline: true, zerolinecolor: 'rgba(255,255,255,0.1)'},
      xaxis: {...darkLayout().xaxis, title:{text:'PSO Iteration'}, range:[0, TOTAL_ITERS]},
      margin: {l:50, r:16, t:16, b:46},
      shapes:[
        {type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:10,y1:10,
          line:{color:'rgba(0,212,255,0.3)',width:1,dash:'dash'}},
        {type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:30,y1:30,
          line:{color:'rgba(0,255,157,0.45)',width:1.5,dash:'dash'}}
      ],
      annotations:[
        {x:0.97, y:10, xref:'paper', yref:'y', text:'✅ Good', showarrow:false, font:{color:'#00d4ff', size:9}},
        {x:0.97, y:30, xref:'paper', yref:'y', text:'🚀 Excellent', showarrow:false, font:{color:'#00ff9d', size:9}},
      ]
    }, cfg);

  try {
    const response = await fetch(`${API_BASE}/pso/run`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ n_particles, fog, pointing_error: pe, cn2 })
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const reader  = response.body.getReader();
    const decoder = new TextDecoder();
    let gBestH = [], meanH = [], iterCount = 0, lastUI = 0, buffer = '';

    while (true) {
      const {value, done} = await reader.read();
      if (done || !psoRunning) break;

      buffer += decoder.decode(value, {stream: true});
      const lines = buffer.split('\n');
      buffer = lines.pop();

      for (let line of lines) {
        if (!line.trim()) continue;
        let res;
        try { res = JSON.parse(line); } catch(e) { continue; }

        iterCount++;
        gBestH.push(res.gbest_fit);
        meanH.push(res.mean_fit);

        const elapsed = Date.now() - psoUserRunStart;
        updateProgressBar(iterCount, TOTAL_ITERS, false, elapsed);

        // Cheap label updates every frame
        document.getElementById('pso-iters').textContent = iterCount;
        document.getElementById('pso-best').textContent  = res.gbest_fit.toFixed(2) + ' dB';
        const gain = res.gbest_fit - res.baseline;
        document.getElementById('pso-gain').textContent  = (gain >= 0 ? '+' : '') + gain.toFixed(2) + ' dB';
        
        // Ensure Gauge and Bar chart are physically locked to the manual sweep
        updateFSOGauge(res.gbest_fit);
        drawAlgoCompare({ gbest_fit: res.gbest_fit, baseline: res.baseline });

        const now = performance.now();
        if (now - lastUI > 150) {
          const xArr = Array.from({length: gBestH.length}, (_, i) => i);
          Plotly.react('psoConv', [
            {x:xArr, y:gBestH, name:'Optimal Link', line:{color:'#00d4ff', width:2.5},
              type:'scatter', fill:'tozeroy', fillcolor:'rgba(0,212,255,0.06)'},
          ], { ...darkLayout(),
            yaxis: {...darkLayout().yaxis, title:{text:'Link Margin (dB)'},
              autorange: true, zeroline: true, zerolinecolor: 'rgba(255,255,255,0.1)'},
            xaxis: {...darkLayout().xaxis, title:{text:'PSO Iteration'}, range:[0, TOTAL_ITERS]},
            margin: {l:50, r:16, t:16, b:46},
            shapes:[
              {type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:10,y1:10,
                line:{color:'rgba(0,212,255,0.3)',width:1,dash:'dash'}},
              {type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:30,y1:30,
                line:{color:'rgba(0,255,157,0.45)',width:1.5,dash:'dash'}}
            ],
            annotations:[
              {x:0.97, y:10, xref:'paper', yref:'y', text:'✅ Good', showarrow:false, font:{color:'#00d4ff', size:9}},
              {x:0.97, y:30, xref:'paper', yref:'y', text:'🚀 Excellent', showarrow:false, font:{color:'#00ff9d', size:9}},
            ]
          }, cfg);

          updateFSOGauge(res.gbest_fit);
          drawSwarmState(res);
          drawAlgoCompare(res);
          // updateWeatherBarLive removed — weather chart was deleted
          lastUI = now;
        }
      }
    }

    // Run complete
    const totalMs = Date.now() - psoUserRunStart;
    psoLastRunMs = totalMs;
    // Store in backend state via existing PSO counter adjustment
    try {
      await fetch(`${API_BASE}/pso/live-state`).then(r=>r.json()).then(d => {
        // Use backend's measured cycle to set adaptive countdown
        if (d.cycle_seconds) {
          psoTotalSec     = d.cycle_seconds;
          psoCountdownSec = d.seconds_remaining ?? 60;
        }
      });
    } catch(e) {}

    updateProgressBar(TOTAL_ITERS, TOTAL_ITERS, true, totalMs);
    hideProgressBar();

  } catch(e) {
    console.error('[PSO] Run error:', e);
    document.getElementById('pso-best').textContent = '⚠ Error';
    document.getElementById('pso-gain').textContent = 'Check backend';
    const wrap = document.getElementById('pso-progress-wrap');
    if (wrap) wrap.style.display = 'none';
  }

  psoRunning = false;
  const runBtn = document.getElementById('btn-pso');
  if (runBtn) { runBtn.textContent = '▶ Run PSO'; runBtn.disabled = false; }
}

// ═══ Bootstrap 3D Canvas — draws scene skeleton immediately on load ══════════
function drawEmptySwarm() {
  const timeSec = Date.now() / 1000;
  const satId = (Math.floor(timeSec / 120) % 24) + 1;
  const satX = Math.sin(timeSec / 8) * 8;   // Reduced from 15 to stay inside [-12, 12] zoom bounds
  const satY = Math.cos(timeSec / 12) * 3;  // Reduced from 5
  const satZ = 550;

  // Show 8 dim beams ALL pointing toward Ground Hub with small angular offsets
  const BASE_ANGLES_E = [0, 45, 90, 135, 180, 225, 270, 315];
  const BEAM_SECTORS = BASE_ANGLES_E.map((deg, i) => {
    const rad = deg * Math.PI / 180;
    const err = 2.0;  // idle pointing error (km) — tighter spread
    return {
      label: `Beam-${i+1}`,
      bx: err * Math.cos(rad + timeSec * 0.05 * (i % 2 === 0 ? 1 : -1)),
      by: err * Math.sin(rad + timeSec * 0.05 * (i % 2 === 0 ? 1 : -1))
    };
  });


  const traces = [];
  BEAM_SECTORS.forEach((b, i) => {
    traces.push({
      type:'scatter3d', mode:'lines',
      x:[satX, b.bx], y:[satY, b.by], z:[satZ, 0],
      line:{ color:'rgba(148,163,184,0.4)', width:2.5, dash:'dot' }, // brighter and thicker idle beams
      showlegend:false, hoverinfo:'none', name:b.label
    });
    traces.push({
      type:'scatter3d', mode:'markers',
      x:[b.bx], y:[b.by], z:[0],
      marker:{ size:4, color:'rgba(100,116,139,0.4)', symbol:'circle' },
      showlegend:false, hoverinfo:'skip'
    });
  });

  // Ground hub + satellite
  traces.push({
    type:'scatter3d', mode:'markers+text',
    x:[0], y:[0], z:[0],
    marker:{size:10, color:'#00ff9d', symbol:'diamond', line:{color:'#fff',width:1}},
    text:['Ground Hub'], textposition:'bottom right',
    textfont:{color:'#00ff9d', size:11, family:'monospace'},
    showlegend:false
  });
  traces.push({
    type:'scatter3d', mode:'markers+text',
    x:[satX], y:[satY], z:[satZ],
    marker:{size:12, color:'#e2e8f0', symbol:'square', line:{color:'#00d4ff',width:2}},
    text:[`  LEO SAT-${satId}`], textposition:'top left',
    textfont:{color:'#00d4ff', size:12, family:'monospace'},
    showlegend:false
  });
  traces.push({
    type:'scatter3d', mode:'lines',
    x:[satX-4.5, satX+4.5], y:[satY, satY], z:[satZ, satZ], // shorter panels for tightly zoomed chart
    line:{color:'rgba(0,212,255,0.9)', width:18},
    showlegend:false, hoverinfo:'skip'
  });

  Plotly.react('psoSwarm', traces, {
    paper_bgcolor:'rgba(0,0,0,0)',
    font:{color:'#94a3b8', family:'Segoe UI,sans-serif'},
    scene:{
      bgcolor:'rgba(0,0,0,0)',
      aspectmode:'manual', aspectratio:{x:1,y:1,z:0.6},
      xaxis:{title:{text:'X (km)', font:{color:'#7c8fa8',size:10}},
        range:[-12,12], gridcolor:'rgba(255,255,255,0.06)', showbackground:false, tickfont:{color:'#64748b',size:8}},
      yaxis:{title:{text:'Y (km)', font:{color:'#7c8fa8',size:10}},
        range:[-12,12], gridcolor:'rgba(255,255,255,0.06)', showbackground:false, tickfont:{color:'#64748b',size:8}},
      zaxis:{title:{text:'Alt (km)', font:{color:'#7c8fa8',size:10}},
        range:[0,600], gridcolor:'rgba(255,255,255,0.06)', showbackground:false, tickfont:{color:'#64748b',size:8}},
      camera:{eye:{x:1.4, y:-1.3, z:0.7}}
    },
    margin:{l:0,r:0,t:10,b:10}
  }, {responsive:true, displayModeBar:true, scrollZoom:true});
}

// ═══ 3D Swarm Renderer — optimised for low lag ══════════════════════════════
function drawSwarmState(res) {
  if (!res || !res.particles_x || !res.particles_x.length) return;

  const satZ    = 550;
  const timeSec = Date.now() / 1000;
  const satId   = (Math.floor(timeSec / 120) % 24) + 1;
  const satName = `LEO SAT-${satId}`;
  const satX    = Math.sin(timeSec / 8) * 8;   // Reduced to fit in zoomed chart
  const satY    = Math.cos(timeSec / 12) * 3;

  const gbest_fit = res.gbest_fit || 30;
  const snrLinear = Math.pow(10, gbest_fit / 10);
  const speedGbps = Math.log2(1 + snrLinear).toFixed(2);

  // ── 8 Beams ALL pointing TO the Ground Hub — PSO steers each to its sector ──
  // We add a 'Visual Constellation Radius' to ensure the 8 spot beams are 
  // clearly distinct in the 3D space, showing the true diversity of 6G links.
  const BASE_ANGLES = [22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5]; // offset for better 3D perspective
  const CONSTELLATION_RADIUS = 35.0; // km - Umbrella Spread for maximum clarity

  const BEAM_SECTORS = BASE_ANGLES.map((deg, i) => {
    const rad = deg * Math.PI / 180;
    const psoJitter = res.gbest_fit
      ? Math.max(0.5, (40 - Math.min(40, res.gbest_fit)) / 6)
      : 2.0;
      
    const errX = (CONSTELLATION_RADIUS * Math.cos(rad)) + (psoJitter * Math.cos(rad * 4 + timeSec * 0.05));
    const errY = (CONSTELLATION_RADIUS * Math.sin(rad)) + (psoJitter * Math.sin(rad * 4 + timeSec * 0.05));
    
    // Gradient coloring for the 8 beams to prevent 'merged' look
    const hue = Math.round((i / 8) * 60) + 140; // Cyan to Deep Indigo range
    return { label: `Beam-${i + 1}`, bx: errX, by: errY, color: `hsl(${hue}, 100%, 65%)` };
  });


  // Assign per-beam quality using EXACT PSO particle fits
  const fits = res.fits || [];
  const beamTraces = [];
  let bestBeamIdx = 0, bestBeamFit = -Infinity;

  BEAM_SECTORS.forEach((beam, i) => {
    // Precise link quality directly from network performance array
    const beamFit  = fits.length > 0 ? fits[i % fits.length] : 25;

    if (beamFit > bestBeamFit) { bestBeamFit = beamFit; bestBeamIdx = i; }

    // Color: red(poor) → amber(ok) → cyan(good) → green(excellent)
    const norm  = Math.max(0, Math.min(1, (beamFit + 15) / 55));
    const hue   = Math.round(norm * 120);   // 0=red, 60=yellow, 120=green

    const light = Math.round(45 + norm * 40); // Brighter against dark background
    const col   = `hsl(${hue},100%,${light}%)`;
    const wid   = i === bestBeamIdx ? 8 : 3;  // Much thicker beams for clarity

    // Ground footprint marker (coverage circle approximated by marker size)
    beamTraces.push({
      type:'scatter3d', mode:'lines',
      x:[satX, beam.bx], y:[satY, beam.by], z:[satZ, 0],
      line:{ color: col, width: wid },
      hovertemplate: `${beam.label}<br>Link Quality: ${beamFit.toFixed(1)} dB<extra></extra>`,
      name: beam.label, showlegend: true
    });

    // Ground footprint dot — Upgraded for high readability
    beamTraces.push({
      type:'scatter3d', mode:'markers+text',
      x:[beam.bx], y:[beam.by], z:[0],
      marker:{ size: i === bestBeamIdx ? 10 : 6, color: col,
               symbol: 'circle', line:{ color: '#fff', width: 0.8 } },
      text:[`<b>${beam.label}</b>`], textposition:'top center',
      textfont:{ color: col, size: 10, family:'monospace' },
      showlegend: false, hoverinfo: 'skip'
    });
  });

  // ── PSO Search Particles — show exploration cloud near best beam ──────────
  const px = res.particles_x, py = res.particles_y;
  const bestSector = BEAM_SECTORS[bestBeamIdx];
  
  // Offset particles around the focal footprint but DO NOT shrink them.
  // The native px variance is exactly what the backend swarm spans.
  const pxOffset = px.map(v => bestSector.bx + v);
  const pyOffset = py.map(v => bestSector.by + v);

  const particleTrace = {
    type:'scatter3d', mode:'markers',
    x: pxOffset, y: pyOffset, z: px.map(() => 0),
    marker:{
      size: 5, color: fits,      // Reduced from 10 to 5 per user request
      colorscale:[[0,'#ff4757'],[0.4,'#ffb700'],[1,'#00d4ff']], // Ends in Cyan instead of green to separate from optimal beam
      cmin: -15, cmax: 40, opacity: 1.0,
      line:{ color:'rgba(255,255,255,0.6)', width: 0.5 }, // Softer white borders
      colorbar:{ title:{text:'PSO Fitness (dB)', side:'right'},
        thickness:8, len:0.45, x:1.02, tickfont:{color:'#64748b', size:9} }
    },
    hovertemplate:'PSO Particle<br>Fitness: %{marker.color:.1f} dB<extra></extra>',
    name:'PSO Particles', showlegend: true
  };

  // ── 8 User Clusters / Ground Receiver Sites ──────────────────────────
  // This visually explains why the 8 beams and particles are searching 
  // in specific spots: they are targeting these distributed user sites.
  // ── 8 User Clusters / Ground Receiver Sites ──────────────────────────
  const receiverSites = BEAM_SECTORS.map((beam, i) => ({
    type:'scatter3d', mode:'markers+text',
    x:[beam.bx], y:[beam.by], z:[0],
    marker:{size: i === bestBeamIdx ? 12 : 8, color: i === bestBeamIdx ? '#00ff9d' : 'rgba(0,212,255,0.6)', 
             symbol:'circle', line:{color:'#fff',width:1.0}},
    text:[`<b>Site-${i+1}</b>`], textposition:'bottom center',
    textfont:{color: i === bestBeamIdx ? '#00ff9d' : '#94a3b8', size:12, family:'monospace'},
    showlegend:false, hoverinfo: 'skip'
  }));

  // ── Data Pulse Animations (Real-time Flow) ────────────────────────────────
  const timePulse = performance.now() / 1000;
  const pulseTraces = [];
  
  // 1. Service pulses: Internet data flowing from Sat -> Sites (Downward)
  BEAM_SECTORS.forEach((beam, i) => {
    // Stagger starts so pulses don't move in a single flat ring
    const sPos = (timePulse * 0.7 + (i * 0.15)) % 1.0;
    pulseTraces.push({
      type:'scatter3d', mode:'markers',
      x:[satX + (beam.bx - satX) * sPos],
      y:[satY + (beam.by - satY) * sPos],
      z:[satZ + (0 - satZ) * sPos],
      marker:{size:6, color: beam.color || '#00ff9d', symbol:'diamond',
              line:{color:'#fff', width:0.5}},
      showlegend:false, hoverinfo: 'skip'
    });
  });

  // 2. Feeder pulses: Bi-directional (Sat ↔ Hub)
  // Uplink: Instructions from Hub to Satellite (Moves UP)
  const fUp = (timePulse * 1.1) % 1.0;
  // bestSector is already defined at line 778.
  pulseTraces.push({
    type:'scatter3d', mode:'markers',
    x:[0 + (satX - 0) * fUp], y:[0 + (satY - 0) * fUp], z:[0 + (satZ - 0) * fUp],
    marker:{size:9, color:'#fbbf24', symbol:'diamond', line:{color:'#fff', width:1}},
    name:'Uplink Pulse', showlegend:false, hoverinfo: 'skip'
  });
  // Downlink: Backhaul internet from Hub via Feeder (Moves DOWN)
  const fDown = (1.0 - (timePulse * 0.9) % 1.0);
  pulseTraces.push({
    type:'scatter3d', mode:'markers',
    x:[satX + (0 - satX) * fDown], y:[satY + (0 - satY) * fDown], z:[satZ + (0 - satZ) * fDown],
    marker:{size:9, color:'#fbbf24', symbol:'diamond', line:{color:'#fff', width:1}},
    name:'Downlink Pulse', showlegend:false, hoverinfo: 'skip'
  });

  // ── Satellite & Ground Hub ────────────────────────────────────────────────
  const gsBody = {
    type:'scatter3d', mode:'markers+text',
    x:[0], y:[0], z:[0],
    marker:{size:12, color:'#00ff9d', symbol:'diamond', line:{color:'#fff',width:1}},
    text:['<b>Ground Hub (Gateway)</b>'], textposition:'bottom right',
    textfont:{color:'#00ff9d', size:11, family:'monospace'},
    showlegend:false, name:'Ground Hub'
  };
  const satBody = {
    type:'scatter3d', mode:'markers+text',
    x:[satX], y:[satY], z:[satZ],
    marker:{size:12, color:'#e2e8f0', symbol:'square', line:{color:'#00d4ff',width:2}},
    text:[`  ${satName}`], textposition:'top left',
    textfont:{color:'#00d4ff', size:12, family:'monospace'},
    showlegend:false, name:satName
  };
  const satPanels = {
    type:'scatter3d', mode:'lines',
    x:[satX-4.5, satX+4.5], y:[satY, satY], z:[satZ, satZ], // scaled down to fit zoom bounds
    line:{color:'rgba(0,212,255,0.9)', width:18},
    showlegend:false, hoverinfo:'skip'
  };

  // ── Primary Feeder Link (Ground Hub ↔ Satellite Backhaul) ────────────
  // This is the link that carries the 'Internet' and 'Slicing Instructions'
  // from the SAC RL Slicer (at the Hub) up to the Satellite.
  const feederLink = {
    type:'scatter3d', mode:'lines',
    x:[0, satX], y:[0, satY], z:[0, satZ],
    line:{ color: '#fbbf24', width: 10, dash: 'solid' }, // Thick Gold Beam
    name: 'Primary Feeder (Backhaul)', showlegend: true,
    hovertemplate: 'Primary Feeder Link<br>Hub ↔ Sat Integrity: High<extra></extra>'
  };

  // Status bar
  const dist = Math.sqrt(bestSector.bx**2 + bestSector.by**2);
  const statusEl = document.getElementById('pso-3d-status');
  if (statusEl) {
    statusEl.innerHTML = `<span style="color:#00d4ff;">● ${satName}</span> · 8 Active Spot Beams · Best: <span style="color:#00ff9d;font-weight:bold;">${BEAM_SECTORS[bestBeamIdx].label}</span> · ${bestBeamFit.toFixed(1)} dB · Link Speed: <span style="color:#00ff9d;font-weight:bold;">${speedGbps} Gbps</span>`;
  }

  // Faint networking lines from satellite to each PSO particle so they don't look independent
  const particleLines = {
    type: 'scatter3d', mode: 'lines',
    x: [], y: [], z: [],
    line: { color: 'rgba(0, 212, 255, 0.15)', width: 1, dash: 'solid' }, // Cyan match to satellite so search lines are distinct from active green beam
    showlegend: false, hoverinfo: 'none'
  };
  for (let i = 0; i < pxOffset.length; i++) {
    particleLines.x.push(satX, pxOffset[i], null);
    particleLines.y.push(satY, pyOffset[i], null);
    particleLines.z.push(satZ, 0, null);
  }

  const allTraces = [...beamTraces, ...receiverSites, feederLink, ...pulseTraces, particleLines, particleTrace, gsBody, satBody, satPanels];

  Plotly.react('psoSwarm', allTraces, {
    paper_bgcolor:'rgba(0,0,0,0)', font:{color:'#94a3b8', family:'Segoe UI,sans-serif'},
    scene:{
      bgcolor:'rgba(0,0,0,0)', aspectmode:'manual', aspectratio:{x:1,y:1,z:0.6},
      xaxis:{ title:{text:'X (km)', font:{color:'#7c8fa8',size:10}},
        range:[-60,60], gridcolor:'rgba(255,255,255,0.06)', showbackground:false, tickfont:{color:'#64748b',size:8} },
      yaxis:{ title:{text:'Y (km)', font:{color:'#7c8fa8',size:10}},
        range:[-60,60], gridcolor:'rgba(255,255,255,0.06)', showbackground:false, tickfont:{color:'#64748b',size:8} },
      zaxis:{ title:{text:'Alt (km)', font:{color:'#7c8fa8',size:10}},
        range:[0,600], gridcolor:'rgba(255,255,255,0.06)', showbackground:false, tickfont:{color:'#64748b',size:8} },
      camera:{eye:{x:1.8, y:-1.8, z:1.0}}
    },
    legend:{ x:0.01, y:0.99, bgcolor:'rgba(0,0,0,0.35)',
      bordercolor:'rgba(255,255,255,0.1)', borderwidth:1, font:{color:'#94a3b8',size:9} },
    margin:{l:0,r:0,t:10,b:10}
  }, {responsive:true, displayModeBar:true, scrollZoom:true});
}

// ═══ FSO Gauge ════════════════════════════════════════════════════════════════
function updateFSOGauge(val) {
  const capped = Math.max(0, Math.min(130, val));
  // Color transitions: red(poor) → amber(ok) → cyan(good) → green(excellent)
  const barColor = capped < 15 ? '#ff4757' : capped < 30 ? '#ffb700' : capped < 50 ? '#00d4ff' : '#00ff9d';
  Plotly.react('fsoGauge', [{
    type:'indicator', mode:'gauge+number', value:capped,
    number:{suffix:' dB', font:{size:32, color: barColor, family:'monospace'}},
    gauge: {
      axis: { range: [0, 130], tickwidth: 1, tickcolor: '#475569', tickfont:{color:'#64748b', size:9} },
      bar: { color: barColor, thickness: 0.28 },  // ← VISIBLE arc fill
      bgcolor: 'rgba(255,255,255,0.04)',
      borderwidth: 0,
      steps: [
        { range: [0,  15],  color: 'rgba(255,71,87,0.18)' },
        { range: [15, 30],  color: 'rgba(255,183,0,0.18)' },
        { range: [30, 60],  color: 'rgba(0,212,255,0.18)' },
        { range: [60, 130], color: 'rgba(0,255,157,0.18)' }
      ],
      threshold:{ line:{ color:'#a855f7', width:3 }, thickness:.78, value:30 }
    }
  }], {
    paper_bgcolor:'rgba(0,0,0,0)', font:{color:'#94a3b8'},
    margin:{l:36,r:36,t:8,b:8}, height:200
  }, cfg);
}

// Weather Bar Logic was removed per user request for layout streamlining.

// ═══ Algo Compare Bar — readable labels ═════════════════════════════════════
function drawAlgoCompare(res) {
  const cats    = ['Baseline', 'PSO Optimal'];
  // Defaults now positive — APD optics baseline ~20 dB, PSO pushes to ~40 dB
  const base_db = res ? res.baseline  : 20.0;
  const opt_db  = res ? res.gbest_fit : 38.0;

  const pb = Math.max(0, base_db);

  Plotly.react('algoCompare', [{
    type:'bar', x:cats, y:[pb, opt_db],
    marker:{
      color:['rgba(255,183,0,0.85)','rgba(0,255,157,0.85)'],
      line:{color:['#ffb700','#00ff9d'], width:1.5}
    },
    text:[pb.toFixed(1)+' dB', opt_db.toFixed(1)+' dB'],
    textposition:'outside',
    textfont:{color:'#e2e8f0', size:12, family:'monospace'}
  }], {
    paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:{color:'#94a3b8'},
    yaxis:{color:'#475569', gridcolor:'rgba(255,255,255,0.05)',
      title:{text:'Link Margin (dB)', font:{color:'#7c8fa8', size:11}},
      range:[0, Math.max(opt_db * 1.25, 45)],
      zeroline:true, zerolinecolor:'rgba(255,255,255,0.1)'},
    xaxis:{color:'#64748b', tickfont:{size:13, color:'#e2e8f0'}, tickangle:0},
    margin:{l:55, r:10, t:10, b:40},
    // Quality threshold reference lines
    shapes:[
      {type:'line', xref:'paper', yref:'y', x0:0, x1:1, y0:10, y1:10,
        line:{color:'rgba(0,212,255,0.3)', width:1, dash:'dash'}},
      {type:'line', xref:'paper', yref:'y', x0:0, x1:1, y0:30, y1:30,
        line:{color:'rgba(0,255,157,0.4)', width:1.5, dash:'dash'}}
    ],
    annotations:[
      {x:0.97, y:10, xref:'paper', yref:'y', text:'✅ Good (10 dB)', showarrow:false, font:{color:'#00d4ff', size:9}},
      {x:0.97, y:30, xref:'paper', yref:'y', text:'🚀 Excellent (30 dB)', showarrow:false, font:{color:'#00ff9d', size:9}}
    ]
  }, cfg);
}

// ── 3D Theater Mode Logic ───────────────────────────────────────────────────
let psoTheaterActive = false;

function togglePsoTheaterMode(event) {
  const container = document.getElementById('pso-card-container');
  const btn = event ? event.currentTarget : null;
  
  psoTheaterActive = !psoTheaterActive;
  
  if (psoTheaterActive) {
    container.classList.add('pso-theater-mode');
    if (btn) btn.innerHTML = '<span>Exit Horizon</span> ✕';
    if (btn) btn.style.background = 'rgba(255,71,87,0.2)';
    if (btn) btn.style.borderColor = 'rgba(255,71,87,0.4)';
    if (btn) btn.style.color = '#ff4757';
    // Force a scroll to top so the theater mode is fully visible
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    container.classList.remove('pso-theater-mode');
    if (btn) btn.innerHTML = '<span>Full Horizon</span> ⛶';
    if (btn) btn.style.background = 'rgba(0,212,255,0.1)';
    if (btn) btn.style.borderColor = 'rgba(0,212,255,0.3)';
    if (btn) btn.style.color = '#00d4ff';
  }
  
  // Plotly needs a push to recalculate with new container dimensions
  setTimeout(() => {
    Plotly.Plots.resize('psoSwarm');
  }, 100);
}

