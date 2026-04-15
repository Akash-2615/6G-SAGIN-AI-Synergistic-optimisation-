// ═══════════════════════════════════════════════════
// TAB 4: JPTA & SLICING — Fully Autonomous Live Mode
// Powered by true Deep Reinforcement Learning (SAC)
// ═══════════════════════════════════════════════════

let jptaLivePoller = null;

function _renderSlicingCharts(s, state) {
  // ── Bar chart (Autonomous Array) ──
  Plotly.react('slicingBar', [
    { x:s.beams, y:s.embb,     name:'eMBB',          type:'bar', marker:{color:'rgba(0,136,255,.85)'}, hovertemplate: '%{y}% (%{customdata} Mbps)<extra></extra>', customdata: s.embb.map(v => (v/100*200).toFixed(1)) },
    { x:s.beams, y:s.urllc,    name:'URLLC',         type:'bar', marker:{color:'rgba(239,68,68,.85)'}, hovertemplate: '%{y}% (%{customdata} Mbps)<extra></extra>', customdata: s.urllc.map(v => (v/100*200).toFixed(1)) },
    { x:s.beams, y:s.iot,      name:'IoT/mMTC',      type:'bar', marker:{color:'rgba(251,191,36,.85)'}, hovertemplate: '%{y}% (%{customdata} Mbps)<extra></extra>', customdata: s.iot.map(v => (v/100*200).toFixed(1)) },
    { x:s.beams, y:s.backhaul, name:'Satellite BH',  type:'bar', marker:{color:'rgba(168,85,247,.85)'}, hovertemplate: '%{y}% (%{customdata} Mbps)<extra></extra>', customdata: s.backhaul.map(v => (v/100*200).toFixed(1)) },
    { x:s.beams, y:s.guard,    name:'Reserved',      type:'bar', marker:{color:'rgba(16,185,129,.85)'}, hovertemplate: '%{y}% (%{customdata} Mbps)<extra></extra>', customdata: s.guard.map(v => (v/100*200).toFixed(1)) }
  ], {
    ...darkLayout(), barmode:'stack',
    yaxis:  { ...darkLayout().yaxis, title:{text:'Resource Blocks %'}, range:[0, 105] },
    xaxis:  { ...darkLayout().xaxis },
    margin: { l:50, r:16, t:20, b:46 },
    // 🚀 Smooth neural slicing transitions
    transition: { duration: 300, easing: 'cubic-in-out' },
    frame: { duration: 300 }
  }, cfg);

  // Sync Live Network Load Badge (Visible in header near RL mode)
  const lBadge = document.getElementById('jpta-load-badge');
  if (lBadge) {
      // Logic to show numerical mbps load
      const mbps = (s.params.embb + s.params.urllc + s.params.iot).toFixed(1);
      lBadge.textContent = `Network Load: ${mbps} Mbps`;
  }


  // ── Alert badge & Status updates ──
  const alertEl = document.getElementById('slicingAlert');
  if (alertEl) {
    if (state === 'emergency') {
      alertEl.innerHTML = `<span class="badge red" style="animation: pulse-red 2s infinite">⚠ SAC EMERGENCY — URLLC Shift: ${s.params.urllc}% / eMBB dropping to ${s.params.embb}%</span>`;
    } else if (state === 'congested') {
      alertEl.innerHTML = `<span class="badge amber" style="animation: pulse-amber 2s infinite">⚡ SAC Traffic Spike — URLLC stabilized at ${s.params.urllc}%, eMBB throttling</span>`;
    } else {
      alertEl.innerHTML = `<span class="badge green">✓ SAC Optimal — eMBB ${s.params.embb}% / URLLC ${s.params.urllc}% locked</span>`;
    }
  }

  // Sync index.html live header badges
  const bState = document.getElementById('slicing-live-state');
  if (bState) {
    bState.className = state === 'emergency' ? 'badge red' : state === 'congested' ? 'badge amber' : 'badge green';
    bState.textContent = `Network State: ${state.toUpperCase()}`;
  }
}

function _renderLatencyBox(state) {
  // URLLC sub-ms, eMBB ~10ms — log-scale box plot
  // Real-time jitter generation
  const urllcLat = Array.from({length:200}, () => 0.5 + Math.abs((Math.random()-0.5) * 0.6));
  const embbLat  = Array.from({length:200}, () => 10  + Math.abs((Math.random()-0.5) * 10));

  // Emergency mode: URLLC latency gets stricter due to SAC puncturing
  const urllcMult = state === 'emergency' ? 0.6 : 1.0;

  Plotly.react('latencyBox', [
    { y: urllcLat.map(v => v * urllcMult), type:'box', name:'URLLC', boxpoints:'outliers',
      marker:{color:'#ff4757',size:3}, line:{color:'#ff4757'}, fillcolor:'rgba(255,71,87,.15)' },
    { y: embbLat,                          type:'box', name:'eMBB',  boxpoints:'outliers',
      marker:{color:'#0088ff',size:3}, line:{color:'#0088ff'}, fillcolor:'rgba(0,136,255,.15)' },
  ], {
    ...darkLayout(),
    yaxis:  { ...darkLayout().yaxis, title:{text:'Latency (ms)'} },
    xaxis:  { ...darkLayout().xaxis },
    margin: { l:50, r:16, t:16, b:40 },
  }, cfg);
}

function _renderJPTACharts(d, angle_deg) {
  Plotly.react('squintChart', [
    { x:d.freqs, y:d.phase_angles, name:'Phase-only (squinting)', line:{color:'#ff4757',width:2}, type:'scatter' },
    { x:d.freqs, y:d.jpta_angles,  name:'JPTA (TTD)',             line:{color:'#00d4ff',width:2}, type:'scatter' },
    { x:d.freqs, y:d.freqs.map(()=>angle_deg), name:'Target',    line:{color:'rgba(255,255,255,.3)',width:1,dash:'dash'}, type:'scatter' },
  ], {
    ...darkLayout(),
    xaxis: { ...darkLayout().xaxis, title:{text:'Frequency (GHz)'} },
    yaxis: { ...darkLayout().yaxis, title:{text:'Beam angle (°)'} },
    margin:{ l:50, r:16, t:16, b:46 },
  }, cfg);

  Plotly.react('capChart', [
    { x:d.freqs, y:d.ph_cap, name:'Phase-only', line:{color:'#ff4757',width:1.5}, type:'scatter', fill:'tozeroy', fillcolor:'rgba(255,71,87,.05)' },
    { x:d.freqs, y:d.jt_cap, name:'JPTA',       line:{color:'#00d4ff',width:2},   type:'scatter', fill:'tozeroy', fillcolor:'rgba(0,212,255,.08)' },
  ], {
    ...darkLayout(),
    xaxis: { ...darkLayout().xaxis, title:{text:'Frequency (GHz)'} },
    yaxis: { ...darkLayout().yaxis, title:{text:'Capacity (bits/s/Hz)'} },
    margin:{ l:50, r:16, t:8, b:46 },
  }, cfg);

  // Sync index.html live header badges
  const bAngle = document.getElementById('jpta-live-angle');
  if (bAngle) bAngle.textContent = `Live Target Angle: ${angle_deg.toFixed(2)}°`;
}

// ── AUTONOMOUS POLLING ENGINE ────
async function startAutonomousSlicingTracker() {
  if (jptaLivePoller) clearInterval(jptaLivePoller);

  jptaLivePoller = setInterval(async () => {
    try {
      const res = await fetch(`${API_BASE}/slicing/live`);
      if (!res.ok) return;
      const data = await res.json();
      
      const slicing = data.slicing;
      const jpta = data.jpta;
      const demand = data.demand; // Actual Mbps demand from predictor signal
      
      _renderSlicingCharts(slicing, slicing.condition);
      _renderLatencyBox(slicing.condition);
      _renderJPTACharts(jpta, jpta.angle_deg);

      // ── Input vs Output Visibility ──
      const lBadge = document.getElementById('jpta-load-badge');
      if (lBadge) {
          lBadge.innerHTML = `Predictor Demand: <span style="color:white; font-weight:bold;">${demand.toFixed(1)}</span> Mbps`;
      }

      const aBadge = document.getElementById('jpta-allocation-badge');
      if (aBadge) {
          const allocation = data.allocation || 0;
          aBadge.innerHTML = `RL Allocation: <span style="color:#00ff9d; font-weight:bold;">${allocation.toFixed(1)}</span> Mbps`;
      }

      const accBadge = document.getElementById('jpta-accuracy-badge');
      if (accBadge) {
          const accuracy = data.accuracy || 0;
          accBadge.innerHTML = `Slicing Accuracy: <span style="color:#00d4ff; font-weight:bold;">${accuracy.toFixed(1)}%</span>`;
      }
      
    } catch (err) {
      console.warn("Soft Actor-Critic Sync Error: ", err);
    }
  }, 100);  // High-fidelity 10FPS telemetry for neural jitter tracking
}

function initTab4() {
  // Re-size Plotly canvases securely upon tab opening
  setTimeout(() => {
    try {
      Plotly.Plots.resize('slicingBar');
      Plotly.Plots.resize('squintChart');
      Plotly.Plots.resize('capChart');
      Plotly.Plots.resize('latencyBox');
    } catch(e){}
  }, 50);

  // Engage SAC Autopilot
  startAutonomousSlicingTracker();
}
