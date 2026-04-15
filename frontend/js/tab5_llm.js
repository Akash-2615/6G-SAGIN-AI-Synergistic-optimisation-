// ═══════════════════════════════════════════════════════════════
// TAB 5: Space-Ops LLM — Groq-powered with live telemetry context
// ═══════════════════════════════════════════════════════════════

// Inject pulsing dot CSS once
(function() {
  if (!document.getElementById('pulse-style')) {
    const s = document.createElement('style');
    s.id = 'pulse-style';
    s.textContent = `
      @keyframes pulse-glow {
        0%, 100% { opacity: 1; text-shadow: 0 0 4px #00ff9d; }
        50%       { opacity: 0.3; text-shadow: none; }
      }
      .pulse-dot { animation: pulse-glow 1.6s ease-in-out infinite; }
    `;
    document.head.appendChild(s);
  }
})();

// ── Live right-panel updater (fires on every metricsUpdated pulse) ────────────
function updateLivePanels(d) {
  const MAX_RMSE = 12;  // scale ceiling in Mbps for bar widths

  function set(id, txt)  { const el = document.getElementById(id); if (el) el.textContent = txt; }
  function setW(id, pct) { const el = document.getElementById(id); if (el) el.style.width = Math.min(100, pct) + '%'; }

  // ── Accuracy bars — use REAL accuracy from backend (same as Traffic Predictor gauge) ──
  const lstmAcc   = parseFloat(d.lstm_acc)    || 0;   // e.g. 77.2
  const hybridAcc = parseFloat(d.hybrid_acc)  || 0;   // e.g. 97.3
  const lstmR     = parseFloat(d.lstm_rmse)   || 0;
  const hybridR   = parseFloat(d.hybrid_rmse) || 0;
  const reduction = parseFloat(d.rmse)        || 0;

  // Label: real accuracy % + raw RMSE for engineering reference
  set('lstm-rmse-lbl',   lstmAcc.toFixed(1)   + '%  (RMSE: ' + lstmR.toFixed(4)   + ' Mbps)');
  set('hybrid-rmse-lbl', hybridAcc.toFixed(1) + '%  (RMSE: ' + hybridR.toFixed(4) + ' Mbps)');
  setW('lstm-rmse-bar',   lstmAcc);
  setW('hybrid-rmse-bar', hybridAcc);
  setW('rmse-reduction-bar', reduction);
  set('rmse-reduction-lbl', reduction.toFixed(1) + '%');

  const badge = document.getElementById('rmse-delta-badge');
  if (badge) {
    if (hybridAcc === 0 && lstmAcc === 0) {
      badge.className = 'badge amber';
      badge.textContent = 'Models initializing…';
    } else if (hybridAcc > lstmAcc) {
      const gain = (hybridAcc - lstmAcc).toFixed(1);
      badge.className = 'badge green';
      badge.textContent = '↑ Hybrid +' + gain + '% (Dominant)';
    } else {
      badge.className = 'badge amber';
      badge.textContent = 'Models converging...';
    }
  }


  // ── AI Health Monitor ────────────────────────────────
  set('health-fso',  (parseFloat(d.fso) || 0).toFixed(2));
  set('health-ga-gen', 'Gen ' + (d.ga_gen || '--'));
  set('health-ga-step', d.is_training
    ? (d.training_step || 'Evolving…').slice(0, 42)
    : 'Idle — monitoring for buffer fill');

  const gaDot = document.getElementById('ga-dot');
  if (gaDot) {
    gaDot.style.color = d.is_training ? '#00ff9d' : '#ffb700';
    gaDot.className   = d.is_training ? 'pulse-dot' : '';
  }

  const bufPct = d.replay_buffer_capacity
    ? Math.round((d.replay_buffer_size / d.replay_buffer_capacity) * 100)
    : 0;
  setW('health-buf-bar', bufPct);
  set('health-buf-pct', bufPct + '%');

  const maml = parseFloat(d.adaptation_gain) || 0;
  set('health-maml', maml.toFixed(1) + '%');
  const mamlEl = document.getElementById('health-maml');
  if (mamlEl) mamlEl.style.color = maml > 50 ? '#00ff9d' : maml > 20 ? '#00d4ff' : '#ffb700';
}

window.addEventListener('metricsUpdated', e => updateLivePanels(e.detail || {}));


// ── Chat ──────────────────────────────────────────────────────────────────────
function appendMsg(content, role) {
  const box = document.getElementById('chatBox');
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  const icon = role === 'ai' ? '🛰️' : '👤';
  div.innerHTML = `<div class="avatar ${role}">${icon}</div><div class="bubble ${role}">${content}</div>`;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function appendTyping() {
  const box = document.getElementById('chatBox');
  const div = document.createElement('div');
  div.className = 'msg'; div.id = 'typing-indicator';
  div.innerHTML = `<div class="avatar ai">🛰️</div><div class="bubble ai"><div class="typing"><span></span><span></span><span></span></div></div>`;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function removeTyping() {
  const t = document.getElementById('typing-indicator');
  if (t) t.remove();
}

async function sendChat() {
  const inp     = document.getElementById('chatInput');
  const message = inp.value.trim();
  if (!message) return;
  inp.value = '';

  appendMsg(message, 'user');
  appendTyping();

  // Attach the live simulation state so Gemini can answer with real numbers
  const metrics = window.dashboardMetrics || {};

  try {
    const res = await fetch(`${API_BASE}/llm`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ message, metrics })
    });
    removeTyping();

    if (!res.ok) {
      appendMsg(`<em>Space-Ops LLM returned status ${res.status}. Engine may be restarting.</em>`, 'ai');
      return;
    }

    const data = await res.json();

    // Source badge
    const sourceTag = data.source === 'gemini'
      ? '<span style="font-size:10px;color:#00d4ff;float:right;margin-left:8px;">✦ Gemini AI · 2.0 Flash</span>'
      : data.source === 'local-fallback'
      ? '<span style="font-size:10px;color:#64748b;float:right;margin-left:8px;">⚡ Local Expert</span>'
      : '';

    appendMsg((data.response || '<em>Empty response from inference engine.</em>') + sourceTag, 'ai');
  } catch (e) {
    removeTyping();
    appendMsg('<em>Connection offline. Cannot reach Space-Ops inference core.</em>', 'ai');
  }
}

function injectQuery(q) {
  document.getElementById('chatInput').value = q;
  const t5 = document.getElementById('t5');
  if (!t5.classList.contains('active')) {
    switchTab('t5', document.querySelectorAll('.tab-btn')[4]);
  }
  sendChat();
}
