(function () {
  'use strict';

  const CM = window.CompanionMath;
  const createViz = window.createMatrixMulViz;

  const state = {
    // Steps 1–4 hand-checkable toy preset
    preset: 'triangle6',
    peekHidden: true,
    selectedSnapshot: 0,
    selectedObsStep1: 0,
    centeredView: true,
    covPair: [0, 1],
    alpha: 1.0,
    hatTarget: 0,
    hatStage: 2,

    // Step 5: Getting Closer to "Reality" Lab
    rwKind: 'drone', // 'drone' | 'weather' | 'phones' | 'exact12'
    rwStage: 'fused', // 'raw' | 'glasses' | 'solo' | 'fused'
    rwFocusObs: 0, // which individual observer to highlight alongside fused
    rwActiveMask: [true, true, true],
    rwN: 60,
    rwSeed: 7,
    rwLandmarkAnchor: true
  };

  const vizInstances = {};

  function mountOrUpdateViz(key, selector, A, B, extraOpts) {
    const el = document.querySelector(selector);
    if (!el) return;
    if (vizInstances[key]) {
      vizInstances[key].destroy();
      delete vizInstances[key];
    }
    el.innerHTML = '';
    vizInstances[key] = createViz(
      el,
      Object.assign(
        {
          A,
          B,
          mode: 'falk',
          controls: true,
          editable: false,
          numberFormat: 'fraction',
          shading: true
        },
        extraOpts || {}
      )
    );
  }

  function renderMatrixHTML(M, label, highlightZero) {
    const c = M[0].length;
    const cells = M.map((row) =>
      row
        .map((v) => {
          const isZ = highlightZero && Math.abs(v) < 1e-9;
          return `<div class="mat-cell${isZ ? ' zero' : ''}">${CM.toFraction(v)}</div>`;
        })
        .join('')
    ).join('');
    return `
      <div class="mat-wrap">
        ${label ? `<div class="mat-label">${label}</div>` : ''}
        <div class="mat-box" style="grid-template-columns: repeat(${c}, auto);">
          ${cells}
        </div>
      </div>
    `;
  }

  function renderColVecHTML(vec, label) {
    return renderMatrixHTML(vec.map((v) => [v]), label, false);
  }

  function render2DScatterSVG(pointsList, opts) {
    const o = Object.assign(
      {
        width: 320,
        height: 250,
        range: 8,
        connectTriangle: true,
        highlightIdx: -1,
        title: ''
      },
      opts || {}
    );
    const W = o.width;
    const H = o.height;
    const pad = 28;
    const R = o.range;
    const sx = (x) => pad + ((x + R) / (2 * R)) * (W - 2 * pad);
    const sy = (y) => H - pad - ((y + R) / (2 * R)) * (H - 2 * pad);

    let grid = '';
    const step = R > 8 ? 4 : 2;
    for (let g = -R; g <= R; g += step) {
      const gx = sx(g);
      const gy = sy(g);
      grid += `<line x1="${gx}" y1="${pad}" x2="${gx}" y2="${H - pad}" stroke="${g === 0 ? '#64748b' : '#e2e8f0'}" stroke-width="${g === 0 ? 1.5 : 1}"/>`;
      grid += `<line x1="${pad}" y1="${gy}" x2="${W - pad}" y2="${gy}" stroke="${g === 0 ? '#64748b' : '#e2e8f0'}" stroke-width="${g === 0 ? 1.5 : 1}"/>`;
    }

    let layers = '';
    pointsList.forEach((series) => {
      const X = series.mat;
      const N = X[0].length;
      if (o.connectTriangle && series.connect !== false) {
        const pts = [];
        for (let t = 0; t < N; t++) pts.push(`${sx(X[0][t]).toFixed(1)},${sy(X[1][t]).toFixed(1)}`);
        const tag = series.closed === false ? 'polyline' : 'polygon';
        layers += `<${tag} points="${pts.join(' ')}" fill="${series.fill || 'none'}" stroke="${series.color}" stroke-width="${series.strokeWidth || (series.dashed ? 1.5 : 2)}" ${series.dashed ? 'stroke-dasharray="5 3"' : ''} opacity="${series.opacity !== undefined ? series.opacity : 0.85}"/>`;
      }
      if (series.dots !== false) {
        for (let t = 0; t < N; t++) {
          const cx = sx(X[0][t]);
          const cy = sy(X[1][t]);
          const isHi = t === o.highlightIdx;
          layers += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isHi ? 6.5 : (series.dotRadius || 3.8)}" fill="${series.color}" stroke="#fff" stroke-width="1.2" opacity="${series.dotOpacity !== undefined ? series.dotOpacity : 1}"/>`;
          if (series.showLabels) {
            layers += `<text x="${(cx + 6).toFixed(1)}" y="${(cy - 5).toFixed(1)}" font-size="10" font-weight="700" fill="#334155">#${t + 1}</text>`;
          }
        }
      }
    });

    if (o.ellipses) {
      o.ellipses.forEach((el) => {
        const pts = CM.covarianceEllipsePoints(el.cov, el.center || [0, 0], 56)
          .map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`)
          .join(' ');
        if (pts) {
          layers += `<polygon points="${pts}" fill="${el.fill || 'none'}" stroke="${el.color}" stroke-width="${el.width || 2}" ${el.dashed ? 'stroke-dasharray="4 3"' : ''}/>`;
        }
      });
    }

    if (o.axisLabels) {
      layers += `<text x="${W - pad}" y="${sy(0) - 5}" text-anchor="end" font-size="10" fill="#475569">${o.axisLabels[0]}</text>`;
      layers += `<text x="${sx(0) + 6}" y="${pad + 10}" font-size="10" fill="#475569">${o.axisLabels[1]}</text>`;
    }

    return `
      <svg viewBox="0 0 ${W} ${H}" class="svg-plot" role="img">
        ${grid}
        ${layers}
        ${o.title ? `<text x="10" y="18" font-size="11.5" font-weight="700" fill="#0f172a">${o.title}</text>` : ''}
      </svg>
    `;
  }

  function renderAll() {
    const sc = CM.buildScenario(state.preset);
    if (state.selectedSnapshot >= sc.N) state.selectedSnapshot = 0;

    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-preset') === state.preset);
    });
    const presetBanner = document.getElementById('preset-explainer');
    if (state.preset === 'triangle6') {
      presetBanner.className = 'callout good';
      presetBanner.innerHTML =
        '<strong>Steps 1–4 Warmup — The 6-Snapshot Triangle (Exact 1-Digit Integer Math!):</strong> A hidden point visits the <strong>3 corners of a triangle</strong> <code>(3, 1)</code>, <code>(-3, 1)</code>, <code>(0, -2)</code> twice each (6 snapshots). Each observer gets bumped <code>+3</code> then <code>-3</code> on one pair, so you can verify every <code>+</code>, <code>−</code>, <code>×</code>, <code>ᵀ</code>, and <code>⁻¹</code> step in your head — before applying the same formulas to noisy 2D sensor examples in <strong>Step 5</strong>!';
    } else {
      presetBanner.className = 'callout warn';
      presetBanner.innerHTML =
        '<strong>Comparison Mode — Only 4 Snapshots (2×4 Tables):</strong> Even smaller tables (4 corners of a square)! Notice how all the matrix operations work the exact same way — <em>except</em> 4 snapshots only have <code>4 − 1 = 3</code> zero-mean wiggle directions, which is 1 too few for a 2D world + 3 independent glitches at once, leaving a slight sample overlap!';
    }

    renderStep1(sc);
    renderStep2(sc);
    renderStep3(sc);
    renderStep4(sc);
    renderStep5();
  }

  /* ---------------- STEP 1 ---------------- */
  function renderStep1(sc) {
    const hiddenHost = document.getElementById('step1-hidden-plot');
    if (state.peekHidden) {
      hiddenHost.innerHTML =
        render2DScatterSVG(
          [{ mat: sc.S, color: '#0f172a', fill: 'rgba(15,23,42,0.08)', showLabels: true }],
          { range: 6, highlightIdx: state.selectedSnapshot, title: 'Hidden 2D Truth s (Nobody sees this!)' }
        ) +
        `<div class="mat-expr">${renderMatrixHTML(sc.S, `Hidden Table S (2 × ${sc.N})`, false)}</div>`;
    } else {
      hiddenHost.innerHTML = `
        <div style="height:250px;display:flex;align-items:center;justify-content:center;background:#0f172a;color:#e2e8f0;border-radius:8px;padding:1.2rem;text-align:center;font-weight:600;">
          🔒 Hidden Truth Locked!<br/>Observers NEVER get to peek inside this box — they only see their own warped, noisy sensors on the right.
        </div>
      `;
    }

    const snapBar = document.getElementById('step1-snap-pills');
    snapBar.innerHTML = sc.snapshotLabels
      .map(
        (lbl, idx) =>
          `<button class="pill-btn ${idx === state.selectedSnapshot ? 'active' : ''}" data-snap="${idx}">Snapshot ${lbl}</button>`
      )
      .join('');
    snapBar.querySelectorAll('[data-snap]').forEach((b) =>
      b.addEventListener('click', () => {
        state.selectedSnapshot = Number(b.getAttribute('data-snap'));
        renderAll();
      })
    );

    const obsGrid = document.getElementById('step1-obs-cards');
    const clsNames = ['alice', 'bob', 'clara'];
    obsGrid.innerHTML = sc.observers
      .map(
        (obs, idx) => `
        <div class="obs-card ${clsNames[idx]}">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
            <span class="badge ${clsNames[idx]}">${obs.name}</span>
            <button class="pill-btn ${state.selectedObsStep1 === idx ? 'active' : ''}" data-obs1="${idx}">Inspect Lens</button>
          </div>
          <div style="font-size:0.8rem;color:#475569;margin-bottom:0.4rem;">${obs.role} + shift <code>[${obs.mu[0]}, ${obs.mu[1]}]</code></div>
          ${render2DScatterSVG(
            [
              { mat: obs.part1, color: '#94a3b8', dashed: true },
              { mat: obs.H, color: obs.color, fill: 'rgba(15,118,110,0.07)', showLabels: true }
            ],
            { range: 10, highlightIdx: state.selectedSnapshot, title: `What ${obs.short} Sees: h_${obs.id}` }
          )}
          <div class="mat-expr" style="justify-content:center;">
            ${renderMatrixHTML(obs.A, `Lens A_${obs.id}`, false)}
            <span class="mat-op">· s + ε_${obs.id}</span>
          </div>
        </div>
      `
      )
      .join('');

    obsGrid.querySelectorAll('[data-obs1]').forEach((b) =>
      b.addEventListener('click', () => {
        state.selectedObsStep1 = Number(b.getAttribute('data-obs1'));
        renderAll();
      })
    );

    const obs = sc.observers[state.selectedObsStep1];
    const t = state.selectedSnapshot;
    const sCol = [[sc.S[0][t]], [sc.S[1][t]]];
    const p1Col = [obs.part1[0][t], obs.part1[1][t]];
    const p2Col = [obs.part2[0][t], obs.part2[1][t]];
    const hCol = [obs.H[0][t], obs.H[1][t]];

    document.getElementById('step1-arith-box').innerHTML = `
      <div style="font-weight:700;margin-bottom:0.35rem;">
        Step-by-step for ${obs.name} on Snapshot #${t + 1}: <code>h = A · s + ε</code>
      </div>
      <div class="mat-expr">
        ${renderMatrixHTML(obs.A, `Lens A_${obs.id} (2×2)`, false)}
        <span class="mat-op">×</span>
        ${renderColVecHTML([sc.S[0][t], sc.S[1][t]], `s (#${t + 1})`)}
        <span class="mat-op">=</span>
        ${renderColVecHTML(p1Col, 'Part 1: Shared (A·s)')}
        <span class="mat-op">+</span>
        ${renderColVecHTML(p2Col, `Part 2: Private ε_${obs.id}`)}
        <span class="mat-op">=</span>
        ${renderColVecHTML(hCol, `Observed h_${obs.id}`)}
      </div>
    `;

    mountOrUpdateViz('step1LensViz', '#step1-lens-viz', obs.A, sc.S, {
      mode: 'geometry2d',
      controls: true
    });
    mountOrUpdateViz('step1FalkViz', '#step1-falk-viz', obs.A, sCol, {
      mode: 'falk',
      controls: false
    });
  }

  /* ---------------- STEP 2 ---------------- */
  function renderStep2(sc) {
    const clsNames = ['alice', 'bob', 'clara'];
    document.getElementById('step2-cards').innerHTML = sc.observers
      .map((obs, idx) => {
        const shownMat = state.centeredView ? obs.Hc : obs.H;
        return `
          <div class="obs-card ${clsNames[idx]}">
            <span class="badge ${clsNames[idx]}">${obs.name}</span>
            <div style="font-size:0.82rem;margin:0.4rem 0;">
              Average of ${obs.short}'s ${sc.N} readings: <code>μ_${obs.id} = [${CM.toFraction(obs.muHat[0])}, ${CM.toFraction(obs.muHat[1])}]</code>
            </div>
            ${render2DScatterSVG(
              [{ mat: shownMat, color: obs.color, fill: 'rgba(79,70,229,0.07)', showLabels: true }],
              {
                range: 10,
                title: state.centeredView
                  ? `Centered h_${obs.id} − μ_${obs.id} (now centered at 0!)`
                  : `Raw uncentered h_${obs.id}`
              }
            )}
            <div class="mat-expr">
              ${renderMatrixHTML(shownMat, state.centeredView ? `Centered Table H̃_${obs.id} (2×${sc.N})` : `Raw Table H_${obs.id} (2×${sc.N})`, false)}
            </div>
          </div>
        `;
      })
      .join('');
  }

  /* ---------------- STEP 3 ---------------- */
  function renderStep3(sc) {
    const [i, j] = state.covPair;
    const gridHost = document.getElementById('step3-cov-grid');
    let html = '';
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const isDiag = r === c;
        const isSel = r === i && c === j;
        const blk = sc.covBlocks[r][c];
        html += `
          <button class="cov-block-btn ${isDiag ? 'diag' : 'offdiag'} ${isSel ? 'selected' : ''}" data-cov="${r},${c}">
            <div class="cov-block-title">
              Σ<sub>${r + 1}${c + 1}</sub>: ${sc.observers[r].short} × ${sc.observers[c].short}
              ${isDiag ? '⚠️ Tangled' : '✅ Noise = 0!'}
            </div>
            ${renderMatrixHTML(blk, '', false)}
          </button>
        `;
      }
    }
    gridHost.innerHTML = html;
    gridHost.querySelectorAll('[data-cov]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.covPair = btn.getAttribute('data-cov').split(',').map(Number);
        renderAll();
      })
    );

    const obsI = sc.observers[i];
    const obsJ = sc.observers[j];
    const errCross = CM.sampleCov(obsI.part2, obsJ.part2);
    const sigCross = CM.mulMat(CM.mulMat(obsI.A, sc.Sigma_s), CM.transpose(obsJ.A));
    const totalBlk = sc.covBlocks[i][j];
    const isDiag = i === j;

    document.getElementById('step3-detail').innerHTML = `
      <div class="callout ${isDiag ? 'warn' : 'good'}">
        ${
          isDiag
            ? `<strong>Diagonal Block Σ<sub>${i + 1}${i + 1}</sub> (${obsI.short} with ${obsI.short}):</strong> When ${obsI.short}'s glitch multiplies <em>itself</em>, <code>(+3)×(+3) + (−3)×(−3) = +18</code> — negative times negative is <strong>positive</strong>, so private noise <code>Ψ<sub>${i + 1}</sub></code> stays stuck on top of signal <code>P<sub>${i + 1}</sub></code>!`
            : `<strong>Off-Diagonal Block Σ<sub>${i + 1}${j + 1}</sub> (${obsI.short} with ${obsJ.short}):</strong> ${obsI.short}'s private glitch and ${obsJ.short}'s private glitch happen independently, so their cross-product cancels out to <strong>${state.preset === 'triangle6' ? 'EXACT ZERO' : 'nearly zero'}</strong>! Only the shared world survives!`
        }
      </div>
      <div class="mat-expr">
        ${renderMatrixHTML(totalBlk, `Observed Σ_${i + 1}${j + 1}`, false)}
        <span class="mat-op">=</span>
        ${renderMatrixHTML(sigCross, `Shared Signal A_${i + 1} Σ_s A_${j + 1}ᵀ`, false)}
        <span class="mat-op">+</span>
        ${renderMatrixHTML(errCross, `Glitch Cross-Term Cov(ε_${i + 1}, ε_${j + 1})`, true)}
      </div>
      <div style="font-size:0.86rem;color:#475569;margin-top:0.4rem;">
        Exact Falk Row × Column multiplication <code>H̃_${i + 1} × H̃_${j + 1}ᵀ</code> (then divide each cell by <code>N = ${sc.N}</code> snapshots):
      </div>
    `;

    mountOrUpdateViz('step3Falk', '#step3-falk-viz', obsI.Hc, CM.transpose(obsJ.Hc), {
      mode: 'falk',
      controls: true
    });
  }

  /* ---------------- STEP 4 ---------------- */
  function renderStep4(sc) {
    const seesaw = CM.twoObserverSeesaw(sc, state.alpha);
    document.getElementById('alpha-val').textContent = state.alpha.toFixed(2);

    document.getElementById('step4-seesaw').innerHTML = `
      <div class="grid-2" style="align-items:center;">
        <div>
          <div style="font-weight:700;margin-bottom:0.3rem;">Hidden Split Changes Wildly as You Drag α = ${state.alpha.toFixed(2)}:</div>
          <div class="mat-expr">
            ${renderMatrixHTML(seesaw.P1_new, "Alice's Signal P'₁ = α² P₁", false)}
            ${renderMatrixHTML(seesaw.Psi1_new, "Alice's Noise Ψ'₁", false)}
          </div>
          <div class="mat-expr">
            ${renderMatrixHTML(seesaw.P2_new, "Bob's Signal P'₂ = P₂ / α²", false)}
            ${renderMatrixHTML(seesaw.Psi2_new, "Bob's Noise Ψ'₂", false)}
          </div>
        </div>
        <div>
          <div style="font-weight:700;margin-bottom:0.3rem;">...Yet Alice & Bob's 4×4 Observable Covariance Matrix NEVER Moves!</div>
          <div class="mat-expr">
            ${renderMatrixHTML(seesaw.matrix4x4, 'Frozen 4×4 Matrix [Σ₁₁, Σ₁₂; Σ₂₁, Σ₂₂]', false)}
          </div>
        </div>
      </div>
    `;

    const a = state.hatTarget;
    const partners = [0, 1, 2].filter((m) => m !== a);
    const b = partners[0];
    const c = partners[1];
    const hat = CM.recoverTarget(sc, a, b, c);

    document.querySelectorAll('[data-hat-target]').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.getAttribute('data-hat-target')) === a);
    });
    document.querySelectorAll('[data-hat-stage]').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.getAttribute('data-hat-stage')) === state.hatStage);
    });

    const f = hat.Sigma_cb;
    document.getElementById('step4-inverse-box').innerHTML = `
      <div style="font-weight:700;margin-bottom:0.35rem;">
        How the 2×2 "Undo Button" (Inverse) Works on the Fulcrum <code>Σ<sub>${c + 1}${b + 1}</sub></code> (${sc.observers[c].short} × ${sc.observers[b].short}):
      </div>
      <div style="font-size:0.86rem;color:#334155;margin-bottom:0.4rem;">
        For any 2×2 matrix <code>[a, b; c, d]</code>: (1) find its area <code>det = a·d − b·c = (${CM.toFraction(f[0][0])})(${CM.toFraction(f[1][1])}) − (${CM.toFraction(f[0][1])})(${CM.toFraction(f[1][0])}) = ${CM.toFraction(hat.det)}</code>;
        (2) swap diagonal <code>a ↔ d</code>, flip signs on <code>b, c</code>, and divide by <code>${CM.toFraction(hat.det)}</code>:
      </div>
      <div class="mat-expr">
        ${renderMatrixHTML(hat.Sigma_cb, `Fulcrum Σ_${c + 1}${b + 1}`, false)}
        <span class="mat-op">→ Inverse →</span>
        ${renderMatrixHTML(hat.invFulcrum, `Σ_${c + 1}${b + 1}⁻¹`, false)}
        <span class="mat-op">Check: Σ·Σ⁻¹ =</span>
        ${renderMatrixHTML(CM.mulMat(hat.Sigma_cb, hat.invFulcrum), 'Identity I₂', false)}
      </div>
    `;

    document.getElementById('step4-hat-summary').innerHTML = `
      <div class="mat-expr">
        ${renderMatrixHTML(hat.Sigma_ab, `Σ_${a + 1}${b + 1}`, false)}
        <span class="mat-op">×</span>
        ${renderMatrixHTML(hat.invFulcrum, `Σ_${c + 1}${b + 1}⁻¹ (Fulcrum)`, false)}
        <span class="mat-op">×</span>
        ${renderMatrixHTML(hat.Sigma_ca, `Σ_${c + 1}${a + 1}`, false)}
        <span class="mat-op">=</span>
        ${renderMatrixHTML(hat.P_hat, `Recovered Signal P_${a + 1}`, false)}
        <span class="mat-op">(True P_${a + 1}:</span>
        ${renderMatrixHTML(hat.trueP, 'Exact Truth', false)}
        <span class="mat-op">)</span>
      </div>
      <div class="mat-expr">
        ${renderMatrixHTML(hat.Sigma_aa, `Diagonal Σ_${a + 1}${a + 1}`, false)}
        <span class="mat-op">−</span>
        ${renderMatrixHTML(hat.P_hat, `Recovered P_${a + 1}`, false)}
        <span class="mat-op">=</span>
        ${renderMatrixHTML(hat.Psi_hat, `Recovered Glitch Noise Ψ_${a + 1}`, true)}
        <span class="mat-op">(True Ψ_${a + 1}:</span>
        ${renderMatrixHTML(hat.truePsi, 'Exact Truth', true)}
        <span class="mat-op">)</span>
      </div>
    `;

    if (state.hatStage === 1) {
      mountOrUpdateViz('step4HatViz', '#step4-hat-viz', hat.Sigma_ab, hat.invFulcrum, {
        mode: 'falk',
        controls: true
      });
    } else {
      mountOrUpdateViz('step4HatViz', '#step4-hat-viz', hat.leftHalf, hat.Sigma_ca, {
        mode: 'falk',
        controls: true
      });
    }
  }

  /* ---------------- STEP 5: GETTING CLOSER TO "REALITY" ---------------- */
  function renderStep5() {
    const res = CM.runStep5Pipeline({
      kind: state.rwKind,
      N: state.rwN,
      seed: state.rwSeed,
      activeMask: state.rwActiveMask,
      useLandmarkAnchor: state.rwLandmarkAnchor
    });

    // Sync scenario pills, stage buttons, focus buttons, N slider
    document.querySelectorAll('[data-rw-kind]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-rw-kind') === state.rwKind);
    });
    document.querySelectorAll('[data-rw-stage]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-rw-stage') === state.rwStage);
    });
    document.querySelectorAll('[data-rw-focus]').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.getAttribute('data-rw-focus')) === state.rwFocusObs);
    });
    document.querySelectorAll('[data-rw-mask]').forEach((chk) => {
      const m = Number(chk.getAttribute('data-rw-mask'));
      chk.checked = res.options.activeMask[m];
    });

    const nRow = document.getElementById('rw-n-controls');
    nRow.style.display = state.rwKind === 'exact12' ? 'none' : 'flex';
    document.getElementById('rw-n-val').textContent = String(res.N);

    document.getElementById('rw-story').innerHTML = `
      <strong>${res.preset.title}:</strong> ${res.preset.story}
    `;

    const focus = res.perObserver[state.rwFocusObs];
    const conn = res.preset.connectPath;

    // Choose which trajectory layer is shown on the main comparison canvas
    const series = [
      {
        mat: res.targetReality,
        color: '#0f172a',
        dashed: true,
        closed: false,
        connect: conn,
        strokeWidth: 2.3,
        dotRadius: 3.4,
        showLabels: state.rwKind === 'exact12'
      }
    ];

    let plotTitle = '';
    if (state.rwStage === 'raw') {
      plotTitle = `Stage 1: Raw Warped & Shifted Reading (${focus.short})`;
      series.push({
        mat: focus.raw,
        color: focus.color,
        closed: false,
        connect: conn,
        strokeWidth: 1.8
      });
    } else if (state.rwStage === 'glasses') {
      plotTitle = `Stage 2: Corrective Glasses L_m (${focus.short} untwisted, still noisy)`;
      series.push({
        mat: focus.glasses,
        color: focus.color,
        closed: false,
        connect: conn,
        strokeWidth: 1.8
      });
    } else if (state.rwStage === 'solo') {
      plotTitle = `Stage 3: Single-Sensor Denoised ŝ_{m} (${focus.short} alone)`;
      series.push({
        mat: focus.solo,
        color: focus.color,
        closed: false,
        connect: conn,
        strokeWidth: 2.0
      });
    } else {
      plotTitle = `Stage 4: Precision-Fused (${res.activeNames.join(' + ')}) vs. "Reality"!`;
      // Show faint individual glasses of active sensors in the background so you SEE what is being fused!
      res.perObserver.forEach((po, m) => {
        if (res.options.activeMask[m]) {
          series.push({
            mat: po.glasses,
            color: po.color,
            closed: false,
            connect: conn,
            strokeWidth: 1.0,
            opacity: 0.25,
            dotOpacity: 0.28,
            dotRadius: 2.4
          });
        }
      });
      series.push({
        mat: res.fused,
        color: '#dc2626',
        closed: false,
        connect: conn,
        strokeWidth: 2.6,
        dotRadius: 3.8
      });
    }

    document.getElementById('rw-main-plot').innerHTML = render2DScatterSVG(series, {
      width: 500,
      height: 360,
      range: 8,
      connectTriangle: true,
      title: plotTitle,
      axisLabels: state.rwLandmarkAnchor
        ? res.preset.axisLabels
        : ["Bob's Shared Axis 1 (unanchored)", "Bob's Shared Axis 2 (unanchored)"]
    });

    // 2D Noise Ellipse Plot (shows WHY fusing complementary sensors crushes noise!)
    const ellipses = res.perObserver
      .filter((_, m) => res.options.activeMask[m])
      .map((po) => ({
        cov: po.glassesErrCov,
        color: po.color,
        dashed: true,
        width: 1.8
      }));
    ellipses.push({
      cov: res.fusedErrCov,
      color: '#dc2626',
      fill: 'rgba(220, 38, 38, 0.16)',
      width: 2.6
    });

    document.getElementById('rw-ellipse-plot').innerHTML = render2DScatterSVG([], {
      width: 340,
      height: 240,
      range: 3.2,
      connectTriangle: false,
      ellipses,
      title: '1σ Error Ellipses: Dashed = Solo Sensors · Red = Fused!'
    });

    // Quantitative "Distance to Reality" Error Meter Bars
    const maxErr = Math.max(focus.rmsRaw, focus.rmsGlasses, focus.rmsSolo, res.rmsFused, 0.5);
    const pct = (v) => Math.min(100, Math.max(4, (v / maxErr) * 100)).toFixed(1);

    document.getElementById('rw-error-meter').innerHTML = `
      <div style="font-weight:700;font-size:0.9rem;margin-bottom:0.55rem;">
        📏 Average Distance from "Reality" (Lower = Closer!):
      </div>
      <div class="err-bar-row">
        <div class="err-bar-label">
          <span>1. Raw Sensor (${focus.short})</span>
          <code>${focus.rmsRaw.toFixed(2)}</code>
        </div>
        <div class="err-bar-track"><div class="err-bar-fill" style="width:${pct(focus.rmsRaw)}%;background:#94a3b8;"></div></div>
      </div>
      <div class="err-bar-row">
        <div class="err-bar-label">
          <span>2. Corrective Glasses L_m (${focus.short})</span>
          <code>${focus.rmsGlasses.toFixed(2)}</code>
        </div>
        <div class="err-bar-track"><div class="err-bar-fill" style="width:${pct(focus.rmsGlasses)}%;background:${focus.color};"></div></div>
      </div>
      <div class="err-bar-row">
        <div class="err-bar-label">
          <span>3. Solo Denoised ŝ_{m} (${focus.short})</span>
          <code>${focus.rmsSolo.toFixed(2)}</code>
        </div>
        <div class="err-bar-track"><div class="err-bar-fill" style="width:${pct(focus.rmsSolo)}%;background:#2563eb;"></div></div>
      </div>
      <div class="err-bar-row" style="margin-bottom:0;">
        <div class="err-bar-label">
          <span style="color:#dc2626;font-weight:800;">4. Precision-Fused (${res.activeNames.join(' + ')})</span>
          <code style="color:#dc2626;font-weight:800;">${res.rmsFused.toFixed(2)}</code>
        </div>
        <div class="err-bar-track"><div class="err-bar-fill" style="width:${pct(res.rmsFused)}%;background:#dc2626;"></div></div>
      </div>
    `;

    // Explain WHY "reality" is in quotes!
    const quoteNote = document.getElementById('rw-reality-quote-note');
    if (state.rwLandmarkAnchor) {
      quoteNote.className = 'callout good';
      quoteNote.innerHTML =
        '<strong>Why is <em>"reality"</em> in quotes?</strong> Pure cross-observer algebra recovers the exact shape in a shared coordinate system (Bob\'s frame <code>s̃ = A₂·s</code>), because without a ruler nobody knows which way is North or what 1 meter is (Limit 1 of the paper). Right now <strong>2 Reference Landmarks</strong> are pinned, locking that shared map directly onto the true physical axes!';
    } else {
      quoteNote.className = 'callout warn';
      quoteNote.innerHTML =
        '<strong>Unanchored Shared "Reality" (<code>s̃ = A₂·s</code>):</strong> With 0 external landmarks, nobody knows true North or meter scale — yet all 3 sensors STILL fuse onto the <strong>exact same shared trajectory</strong> in Bob\'s coordinate frame! Re-check the box above to pin 2 reference landmarks and rotate/scale into physical axes.';
    }
  }

  /* ---------------- WIRE CONTROLS ---------------- */
  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-preset]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.preset = btn.getAttribute('data-preset');
        renderAll();
      })
    );

    document.getElementById('toggle-peek').addEventListener('change', (e) => {
      state.peekHidden = e.target.checked;
      renderAll();
    });

    document.getElementById('toggle-center').addEventListener('change', (e) => {
      state.centeredView = e.target.checked;
      renderAll();
    });

    document.getElementById('alpha-slider').addEventListener('input', (e) => {
      state.alpha = Number(e.target.value);
      renderStep4(CM.buildScenario(state.preset));
    });

    document.querySelectorAll('[data-hat-target]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.hatTarget = Number(btn.getAttribute('data-hat-target'));
        renderAll();
      })
    );

    document.querySelectorAll('[data-hat-stage]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.hatStage = Number(btn.getAttribute('data-hat-stage'));
        renderAll();
      })
    );

    // Step 5 listeners
    document.querySelectorAll('[data-rw-kind]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.rwKind = btn.getAttribute('data-rw-kind');
        renderStep5();
      })
    );

    document.querySelectorAll('[data-rw-stage]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.rwStage = btn.getAttribute('data-rw-stage');
        renderStep5();
      })
    );

    document.querySelectorAll('[data-rw-focus]').forEach((btn) =>
      btn.addEventListener('click', () => {
        state.rwFocusObs = Number(btn.getAttribute('data-rw-focus'));
        renderStep5();
      })
    );

    document.querySelectorAll('[data-rw-mask]').forEach((chk) =>
      chk.addEventListener('change', () => {
        const m = Number(chk.getAttribute('data-rw-mask'));
        state.rwActiveMask[m] = chk.checked;
        if (!state.rwActiveMask.some(Boolean)) {
          state.rwActiveMask[m] = true;
          chk.checked = true;
        }
        renderStep5();
      })
    );

    document.getElementById('rw-n-slider').addEventListener('input', (e) => {
      state.rwN = Number(e.target.value);
      renderStep5();
    });

    document.getElementById('rw-reroll-btn').addEventListener('click', () => {
      state.rwSeed += 1;
      renderStep5();
    });

    document.getElementById('rw-anchor-toggle').addEventListener('change', (e) => {
      state.rwLandmarkAnchor = e.target.checked;
      renderStep5();
    });

    renderAll();
  });
})();
