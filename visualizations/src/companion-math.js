/**
 * companion-math.js
 * Clean 2D algebra & real-world sensor fusion engine for the High-School Visual Companion to
 * "Basic Algebra for a World Observed Through Imperfect Lenses".
 *
 * Steps 1–4 use the tiny 1-digit integer "Hidden Triangle" (N = 6) so every +, -, *, ^T, ^{-1}
 * step can be checked in your head.
 * Step 5 applies those same formulas to example 2D sensor scenarios
 * (Drone Tracking Cameras, Weather Temp/Humidity Sensors, Crooked Phone Accelerometers,
 * and an Exact 12-Point Orthogonal Benchmark) to show how calibration + corrective glasses +
 * precision-weighted fusion get progressively closer to "reality"!
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.CompanionMath = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function cleanZero(x) {
    return Math.abs(x) < 1e-12 ? 0 : x;
  }

  function zeros(r, c) {
    return Array.from({ length: r }, () => Array(c).fill(0));
  }

  function cloneMat(M) {
    return M.map((row) => row.slice());
  }

  function transpose(M) {
    const r = M.length;
    const c = M[0].length;
    const T = zeros(c, r);
    for (let i = 0; i < r; i++) {
      for (let j = 0; j < c; j++) {
        T[j][i] = cleanZero(M[i][j]);
      }
    }
    return T;
  }

  function addMat(A, B) {
    return A.map((row, i) => row.map((v, j) => cleanZero(v + B[i][j])));
  }

  function subMat(A, B) {
    return A.map((row, i) => row.map((v, j) => cleanZero(v - B[i][j])));
  }

  function scaleMat(c, A) {
    return A.map((row) => row.map((v) => cleanZero(c * v)));
  }

  function mulMat(A, B) {
    const m = A.length;
    const k = A[0].length;
    if (B.length !== k) {
      throw new Error(`Dimension mismatch: ${m}x${k} vs ${B.length}x${B[0].length}`);
    }
    const n = B[0].length;
    const C = zeros(m, n);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let p = 0; p < k; p++) sum += A[i][p] * B[p][j];
        C[i][j] = cleanZero(sum);
      }
    }
    return C;
  }

  function det2x2(M) {
    return cleanZero(M[0][0] * M[1][1] - M[0][1] * M[1][0]);
  }

  function inv2x2(M) {
    const det = det2x2(M);
    if (Math.abs(det) < 1e-11) return null;
    return [
      [cleanZero(M[1][1] / det), cleanZero(-M[0][1] / det)],
      [cleanZero(-M[1][0] / det), cleanZero(M[0][0] / det)]
    ];
  }

  /**
   * Ensure a finite-sample estimated 2x2 noise covariance Psi is symmetric positive definite
   * (clamping tiny negative finite-sample eigenvalues when N is very small).
   */
  function regularizeSPD2x2(M, eps) {
    const floor = eps !== undefined ? eps : 1e-3;
    const s01 = 0.5 * (M[0][1] + M[1][0]);
    let a = M[0][0];
    let d = M[1][1];
    const tr = a + d;
    const disc = Math.sqrt(Math.max(0, (a - d) * (a - d) + 4 * s01 * s01));
    const lamMin = 0.5 * (tr - disc);
    if (lamMin < floor) {
      const bump = floor - lamMin;
      a += bump;
      d += bump;
    }
    return [
      [cleanZero(a), cleanZero(s01)],
      [cleanZero(s01), cleanZero(d)]
    ];
  }

  function rowMeans(X) {
    const N = X[0].length;
    return X.map((row) => cleanZero(row.reduce((a, b) => a + b, 0) / N));
  }

  function centerRows(X, mu) {
    const m = mu || rowMeans(X);
    return X.map((row, i) => row.map((v) => cleanZero(v - m[i])));
  }

  function addOffsetToCols(X, mu) {
    return X.map((row, i) => row.map((v) => cleanZero(v + mu[i])));
  }

  function sampleCov(X, Y) {
    const N = X[0].length;
    const Xc = centerRows(X);
    const Yc = centerRows(Y || X);
    return scaleMat(1 / N, mulMat(Xc, transpose(Yc)));
  }

  function rmsDistance2D(Est, Truth) {
    const N = Truth[0].length;
    let sq = 0;
    for (let t = 0; t < N; t++) {
      const dx = Est[0][t] - Truth[0][t];
      const dy = Est[1][t] - Truth[1][t];
      sq += dx * dx + dy * dy;
    }
    return Math.sqrt(sq / N);
  }

  /* ---------------- STEPS 1–4 TOY SCENARIOS ---------------- */

  function buildScenario(mode) {
    const preset = mode === 'four' ? 'four' : 'triangle6';

    const observerSpecs = [
      {
        id: '1',
        short: 'Alice',
        name: 'Observer 1 — Alice',
        role: 'Rotated + stretched lens',
        color: '#0d9488',
        A: [
          [1, -1],
          [1, 1]
        ],
        mu: [4, -2]
      },
      {
        id: '2',
        short: 'Bob',
        name: 'Observer 2 — Bob (Anchor)',
        role: 'Vertical shear lens',
        color: '#4f46e5',
        A: [
          [1, 0],
          [1, 1]
        ],
        mu: [-3, 2]
      },
      {
        id: '3',
        short: 'Clara',
        name: 'Observer 3 — Clara',
        role: 'Horizontal shear lens',
        color: '#d97706',
        A: [
          [1, 1],
          [0, 1]
        ],
        mu: [2, 3]
      }
    ];

    let S;
    let zeroMeanGlitches;
    let snapshotLabels;

    if (preset === 'triangle6') {
      S = [
        [3, 3, -3, -3, 0, 0],
        [1, 1, 1, 1, -2, -2]
      ];
      snapshotLabels = ['#1 (A)', '#2 (A)', '#3 (B)', '#4 (B)', '#5 (C)', '#6 (C)'];
      zeroMeanGlitches = [
        [
          [3, -3, 0, 0, 0, 0],
          [3, -3, 0, 0, 0, 0]
        ],
        [
          [0, 0, 3, -3, 0, 0],
          [0, 0, 0, 0, 0, 0]
        ],
        [
          [0, 0, 0, 0, 0, 0],
          [0, 0, 0, 0, 3, -3]
        ]
      ];
    } else {
      S = [
        [-2, 2, 2, -2],
        [-2, -2, 2, 2]
      ];
      snapshotLabels = ['#1', '#2', '#3', '#4'];
      zeroMeanGlitches = [
        [
          [2, -2, -2, 2],
          [0, 0, 0, 0]
        ],
        [
          [0, 2, 0, -2],
          [2, 0, -2, 0]
        ],
        [
          [-2, 0, 2, 0],
          [0, -2, 0, 2]
        ]
      ];
    }

    const N = S[0].length;
    const Sigma_s = sampleCov(S, S);

    const observers = observerSpecs.map((spec, idx) => {
      const part1 = mulMat(spec.A, S);
      const zeroMeanErr = zeroMeanGlitches[idx];
      const part2 = addOffsetToCols(zeroMeanErr, spec.mu);
      const H = addMat(part1, part2);
      const muHat = rowMeans(H);
      const Hc = centerRows(H, muHat);
      const trueP = mulMat(mulMat(spec.A, Sigma_s), transpose(spec.A));
      const truePsi = sampleCov(part2, part2);
      return {
        index: idx,
        id: spec.id,
        short: spec.short,
        name: spec.name,
        role: spec.role,
        color: spec.color,
        A: spec.A,
        mu: spec.mu,
        part1,
        zeroMeanErr,
        part2,
        H,
        muHat,
        Hc,
        trueP,
        truePsi
      };
    });

    const covBlocks = Array.from({ length: 3 }, (_, i) =>
      Array.from({ length: 3 }, (__, j) => sampleCov(observers[i].H, observers[j].H))
    );

    return {
      preset,
      N,
      snapshotLabels,
      S,
      Sigma_s,
      observers,
      covBlocks
    };
  }

  function recoverTarget(scenario, a, b, c) {
    const Sigma_ab = scenario.covBlocks[a][b];
    const Sigma_cb = scenario.covBlocks[c][b];
    const Sigma_ca = scenario.covBlocks[c][a];
    const Sigma_aa = scenario.covBlocks[a][a];
    const det = det2x2(Sigma_cb);
    const invFulcrum = inv2x2(Sigma_cb);
    const leftHalf = mulMat(Sigma_ab, invFulcrum);
    const P_hat = mulMat(leftHalf, Sigma_ca);
    const Psi_hat = subMat(Sigma_aa, P_hat);
    return {
      a,
      b,
      c,
      Sigma_ab,
      Sigma_cb,
      Sigma_ca,
      Sigma_aa,
      det,
      invFulcrum,
      leftHalf,
      P_hat,
      Psi_hat,
      trueP: scenario.observers[a].trueP,
      truePsi: scenario.observers[a].truePsi
    };
  }

  function twoObserverSeesaw(scenario, alpha) {
    const P1 = scenario.observers[0].trueP;
    const P2 = scenario.observers[1].trueP;
    const basePsi1 = addMat(scenario.observers[0].truePsi, [[4, 0], [0, 4]]);
    const basePsi2 = addMat(scenario.observers[1].truePsi, [[6, 0], [0, 6]]);
    const S12 = mulMat(
      mulMat(scenario.observers[0].A, scenario.Sigma_s),
      transpose(scenario.observers[1].A)
    );
    const S21 = transpose(S12);

    const a2 = alpha * alpha;
    const invA2 = 1 / a2;
    const P1_new = scaleMat(a2, P1);
    const P2_new = scaleMat(invA2, P2);
    const Psi1_new = addMat(basePsi1, scaleMat(1 - a2, P1));
    const Psi2_new = addMat(basePsi2, scaleMat(1 - invA2, P2));
    const S11 = addMat(P1_new, Psi1_new);
    const S22 = addMat(P2_new, Psi2_new);

    const matrix4x4 = [
      [S11[0][0], S11[0][1], S12[0][0], S12[0][1]],
      [S11[1][0], S11[1][1], S12[1][0], S12[1][1]],
      [S21[0][0], S21[0][1], S22[0][0], S22[0][1]],
      [S21[1][0], S21[1][1], S22[1][0], S22[1][1]]
    ];

    return { alpha, P1_new, P2_new, Psi1_new, Psi2_new, S11, S12, S21, S22, matrix4x4 };
  }

  function buildCorrectiveGlasses(scenario) {
    const recBob = recoverTarget(scenario, 1, 2, 0);
    const P_b = recBob.P_hat;
    const P_b_inv = inv2x2(P_b);
    const s_tilde_true = mulMat(scenario.observers[1].A, scenario.S);

    const glasses = scenario.observers.map((obs, m) => {
      const A_tilde =
        m === 1 ? [[1, 0], [0, 1]] : mulMat(scenario.covBlocks[m][1], P_b_inv);
      const L_m = inv2x2(A_tilde);
      const corrected = mulMat(L_m, obs.Hc);
      const correctedClean = mulMat(L_m, obs.part1);
      return {
        m,
        short: obs.short,
        name: obs.name,
        color: obs.color,
        A_tilde,
        L_m,
        corrected,
        correctedClean
      };
    });

    return { P_b, P_b_inv, s_tilde_true, glasses };
  }

  /* ---------------- STEP 5: REAL-WORLD SCENARIOS & PRECISION FUSION ---------------- */

  function createRng(seed) {
    let a = (seed || 12345) >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randNormal(rng) {
    const u1 = Math.max(1e-9, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function buildPaley12ZeroMeanRows() {
    const qr = new Set([1, 3, 4, 5, 9]);
    const chi = (k) => (k === 0 ? -1 : qr.has(k) ? 1 : -1);
    const rows = [];
    for (let r = 0; r < 11; r++) {
      const row = [1];
      for (let c = 1; c <= 11; c++) row.push(chi((c - 1 - r + 11) % 11));
      rows.push(row);
    }
    return rows;
  }

  const REAL_WORLD_PRESETS = {
    drone: {
      id: 'drone',
      title: '🚁 Drone Flight Path (3 Skewed Tracking Cameras)',
      axisLabels: ['East–West x (m)', 'North–South y (m)'],
      story:
        'A rescue drone flies a smooth 2D figure-8 loop overhead without GPS. Three cheap ground cameras watch from crooked angles: Camera 1 (Alice) is sharp vertically but blurry horizontally; Camera 2 (Bob) is sharp horizontally but blurry vertically; Camera 3 (Clara) has diagonal lens skew and jitter.',
      connectPath: true,
      observers: [
        {
          short: 'Cam 1 (Alice)',
          name: 'Camera 1 — Roof North',
          note: 'Tilted lens · blurry in X, sharp in Y',
          color: '#0d9488',
          A: [
            [1.1, -0.6],
            [0.5, 1.0]
          ],
          mu: [3.2, -2.4],
          noiseShaper: [
            [1.65, 0.15],
            [0.15, 0.35]
          ]
        },
        {
          short: 'Cam 2 (Bob)',
          name: 'Camera 2 — West Tower',
          note: 'Sheared lens · sharp in X, blurry in Y',
          color: '#4f46e5',
          A: [
            [1.0, 0.4],
            [-0.3, 1.1]
          ],
          mu: [-2.8, 2.6],
          noiseShaper: [
            [0.35, -0.1],
            [-0.1, 1.6]
          ]
        },
        {
          short: 'Cam 3 (Clara)',
          name: 'Camera 3 — Field Tripod',
          note: 'Diagonal stretch · moderate diagonal noise',
          color: '#d97706',
          A: [
            [0.9, 0.7],
            [-0.7, 0.9]
          ],
          mu: [1.8, 2.9],
          noiseShaper: [
            [0.95, 0.45],
            [0.45, 0.85]
          ]
        }
      ],
      makeSignal(N) {
        const sx = [];
        const sy = [];
        for (let t = 0; t < N; t++) {
          const th = (2 * Math.PI * t) / N;
          sx.push(4.2 * Math.sin(th));
          sy.push(2.8 * Math.sin(2 * th));
        }
        return centerRows([sx, sy]);
      }
    },

    weather: {
      id: 'weather',
      title: '🌡️ Greenhouse Climate Loop (3 Cheap DIY Sensors)',
      axisLabels: ['Temp Swing (°C)', 'Humidity Swing (%)'],
      story:
        'Across a 24-hour cycle, a greenhouse traces a warm/dry-by-day, cool/humid-by-night 2D loop. Three $2 hobbyist sensors suffer cross-sensitivity (heat changes humidity resistance and vice-versa), constant calibration offsets, and electronic static — with NO laboratory reference thermometer!',
      connectPath: true,
      observers: [
        {
          short: 'Sensor 1 (Alice)',
          name: 'Sensor 1 — Tin Oxide Strip',
          note: 'Strong temp sensitivity · noisy moisture channel',
          color: '#0d9488',
          A: [
            [1.3, -0.4],
            [0.3, 0.9]
          ],
          mu: [2.5, -3.0],
          noiseShaper: [
            [0.4, 0.1],
            [0.1, 1.5]
          ]
        },
        {
          short: 'Sensor 2 (Bob)',
          name: 'Sensor 2 — Polymer Film',
          note: 'Clean moisture channel · noisy temp readout',
          color: '#4f46e5',
          A: [
            [0.8, 0.5],
            [-0.4, 1.2]
          ],
          mu: [-3.1, 1.9],
          noiseShaper: [
            [1.45, -0.2],
            [-0.2, 0.4]
          ]
        },
        {
          short: 'Sensor 3 (Clara)',
          name: 'Sensor 3 — Ceramic Bead',
          note: 'Mixed cross-coupling · balanced noise',
          color: '#d97706',
          A: [
            [1.0, -0.7],
            [0.6, 1.0]
          ],
          mu: [1.4, 2.5],
          noiseShaper: [
            [0.85, 0.3],
            [0.3, 0.9]
          ]
        }
      ],
      makeSignal(N) {
        const sx = [];
        const sy = [];
        for (let t = 0; t < N; t++) {
          const th = (2 * Math.PI * t) / N;
          sx.push(3.8 * Math.cos(th) + 0.7 * Math.cos(2 * th));
          sy.push(-3.1 * Math.cos(th - 0.85) + 0.6 * Math.sin(3 * th));
        }
        return centerRows([sx, sy]);
      }
    },

    phones: {
      id: 'phones',
      title: '📱 Athlete Balance Spiral (3 Crooked Phone Sensors)',
      axisLabels: ['Left–Right Sway', 'Front–Back Sway'],
      story:
        'A physical-therapy patient balances on a wobble board while 3 smartphones are strapped to their vest at unknown crooked angles. Each phone accelerometer records a rotated/tilted 2D sway plus vibration static.',
      connectPath: true,
      observers: [
        {
          short: 'Phone 1 (Alice)',
          name: 'Phone 1 — Chest Pocket',
          note: 'Rotated ~35° · noisy X-axis',
          color: '#0d9488',
          A: [
            [0.82, -0.57],
            [0.57, 0.82]
          ],
          mu: [2.0, -1.8],
          noiseShaper: [
            [1.5, 0.0],
            [0.0, 0.38]
          ]
        },
        {
          short: 'Phone 2 (Bob)',
          name: 'Phone 2 — Side Belt',
          note: 'Rotated −50° · noisy Y-axis',
          color: '#4f46e5',
          A: [
            [0.64, 0.77],
            [-0.77, 0.64]
          ],
          mu: [-2.2, 2.4],
          noiseShaper: [
            [0.38, 0.0],
            [0.0, 1.5]
          ]
        },
        {
          short: 'Phone 3 (Clara)',
          name: 'Phone 3 — Back Strap',
          note: 'Tilted + stretched · diagonal static',
          color: '#d97706',
          A: [
            [1.15, 0.35],
            [-0.25, 0.95]
          ],
          mu: [1.5, 2.2],
          noiseShaper: [
            [0.9, -0.35],
            [-0.35, 0.9]
          ]
        }
      ],
      makeSignal(N) {
        const sx = [];
        const sy = [];
        for (let t = 0; t < N; t++) {
          const u = t / Math.max(1, N - 1);
          const r = 4.4 * (1 - 0.68 * u);
          const th = 4.0 * Math.PI * u;
          sx.push(r * Math.cos(th));
          sy.push(r * Math.sin(th));
        }
        return centerRows([sx, sy]);
      }
    },

    exact12: {
      id: 'exact12',
      title: '🎯 Exact 12-Point Benchmark (0% Calibration Error)',
      axisLabels: ['Hidden x', 'Hidden y'],
      story:
        'A 12-point 2D constellation where all 3 sensors have continuous 2D noise on EVERY point, constructed from orthogonal +/-1 rows so sample cross-errors are literally 0.000 — letting you see pure Precision Fusion with zero finite-sample jitter!',
      connectPath: false,
      observers: [
        {
          short: 'Alice',
          name: 'Sensor 1 — Alice',
          note: 'Blurry in X (var 2.25), sharp in Y (var 0.25)',
          color: '#0d9488',
          A: [
            [1, -1],
            [1, 1]
          ],
          mu: [3, -2],
          noiseShaper: [
            [1.5, 0],
            [0, 0.5]
          ]
        },
        {
          short: 'Bob',
          name: 'Sensor 2 — Bob',
          note: 'Sharp in X (var 0.25), blurry in Y (var 2.25)',
          color: '#4f46e5',
          A: [
            [1, 0],
            [1, 1]
          ],
          mu: [-2, 3],
          noiseShaper: [
            [0.5, 0],
            [0, 1.5]
          ]
        },
        {
          short: 'Clara',
          name: 'Sensor 3 — Clara',
          note: 'Correlated diagonal noise',
          color: '#d97706',
          A: [
            [1, 1],
            [0, 1]
          ],
          mu: [2, 2],
          noiseShaper: [
            [1.0, 0.4],
            [0.4, 0.8]
          ]
        }
      ],
      makeExact() {
        const w = buildPaley12ZeroMeanRows();
        const sx = w[0].map((v, t) => 2 * v + w[2][t]);
        const sy = w[1].map((v, t) => 2 * v + w[3][t]);
        return {
          S: [sx, sy],
          noiseBases: [
            [w[5], w[6]],
            [w[7], w[8]],
            [w[9], w[10]]
          ]
        };
      }
    }
  };

  /**
   * Run the full paper pipeline (Centering -> Three-Cornered Hat -> Corrective Glasses ->
   * Solo Denoising -> Precision-Weighted Multi-Observer Fusion) on a Step 5 scenario!
   */
  function runStep5Pipeline(options) {
    const opts = Object.assign(
      {
        kind: 'drone', // 'drone' | 'weather' | 'phones' | 'exact12'
        N: 60,
        seed: 7,
        activeMask: [true, true, true],
        useLandmarkAnchor: true // true = align to true physical axes s (via 2 landmarks); false = Bob's unanchored frame A_2*s
      },
      options || {}
    );

    const preset = REAL_WORLD_PRESETS[opts.kind] || REAL_WORLD_PRESETS.drone;
    let S;
    let zeroMeanNoises;

    if (preset.id === 'exact12') {
      const ex = preset.makeExact();
      S = ex.S;
      zeroMeanNoises = preset.observers.map((o, idx) =>
        mulMat(o.noiseShaper, ex.noiseBases[idx])
      );
    } else {
      const N = Math.max(12, Math.min(240, Math.round(opts.N || 60)));
      const rng = createRng(opts.seed || 7);
      S = preset.makeSignal(N);
      zeroMeanNoises = preset.observers.map((o) => {
        const z0 = Array.from({ length: N }, () => randNormal(rng));
        const z1 = Array.from({ length: N }, () => randNormal(rng));
        return centerRows(mulMat(o.noiseShaper, [z0, z1]));
      });
    }

    const N = S[0].length;
    const Sigma_s = sampleCov(S, S);

    const observers = preset.observers.map((spec, idx) => {
      const part1 = mulMat(spec.A, S);
      const part2 = addOffsetToCols(zeroMeanNoises[idx], spec.mu);
      const H = addMat(part1, part2);
      const muHat = rowMeans(H);
      const Hc = centerRows(H, muHat);
      const trueP = mulMat(mulMat(spec.A, Sigma_s), transpose(spec.A));
      const truePsi = sampleCov(part2, part2);
      return {
        index: idx,
        short: spec.short,
        name: spec.name,
        note: spec.note,
        color: spec.color,
        A: spec.A,
        mu: spec.mu,
        part1,
        part2,
        H,
        muHat,
        Hc,
        trueP,
        truePsi
      };
    });

    const covBlocks = Array.from({ length: 3 }, (_, i) =>
      Array.from({ length: 3 }, (__, j) => sampleCov(observers[i].H, observers[j].H))
    );

    const baseScenario = { N, S, Sigma_s, observers, covBlocks };

    // 1. Calibrate every observer's (P_m, Psi_m) via Three-Cornered Hat (Step 4 formula!)
    const partnerPairs = [
      [1, 2],
      [2, 0],
      [0, 1]
    ];
    const calibrated = observers.map((obs, m) => {
      const [b, c] = partnerPairs[m];
      const hat = recoverTarget(baseScenario, m, b, c);
      const P_hat = regularizeSPD2x2(hat.P_hat, 1e-2);
      const Psi_hat = regularizeSPD2x2(hat.Psi_hat, 1e-2);
      return {
        m,
        P_hat,
        Psi_hat,
        Psi_inv: inv2x2(Psi_hat)
      };
    });

    // 2. Lock lenses in Anchor Bob's frame (m = 1, S_b = I_2):
    //    Sigma_tilde_s = P_2,   A_tilde_2 = I_2,   A_tilde_m = Sigma_{m,2} * P_2^{-1}
    const Sigma_tilde = calibrated[1].P_hat;
    const Lambda_0 = inv2x2(Sigma_tilde);
    const P2_inv = Lambda_0;

    // Anchor transformation:
    // - Without external landmarks (pure blind calibration): "reality" is Bob's shared basis s_tilde = A_2 * S!
    // - With 2 reference landmarks (pinning Bob's 2x2 basis T = A_2): maps s_tilde -> A_2^{-1} s_tilde = S!
    const anchorToPhysical = opts.useLandmarkAnchor ? inv2x2(observers[1].A) : [[1, 0], [0, 1]];
    const targetReality = opts.useLandmarkAnchor ? S : mulMat(observers[1].A, S);

    const perObserver = observers.map((obs, m) => {
      const A_tilde =
        m === 1 ? [[1, 0], [0, 1]] : mulMat(covBlocks[m][1], P2_inv);
      const L_m = inv2x2(A_tilde);
      const Psi_inv = calibrated[m].Psi_inv;

      // Stage A: Raw reading H
      const raw = obs.H;

      // Stage B: Corrective Glasses L_m * (h_m - mu_m) (then mapped by anchorToPhysical if anchored)
      const glassesBobFrame = mulMat(L_m, obs.Hc);
      const glasses = mulMat(anchorToPhysical, glassesBobFrame);
      const glassesErrCovBob = mulMat(mulMat(L_m, calibrated[m].Psi_hat), transpose(L_m));
      const glassesErrCov = mulMat(
        mulMat(anchorToPhysical, glassesErrCovBob),
        transpose(anchorToPhysical)
      );

      // Stage C: Single-Observer Denoised s_hat_{m} = (Lambda_0 + A_tilde_m^T Psi_m^{-1} A_tilde_m)^{-1} A_tilde_m^T Psi_m^{-1} Hc
      const At = transpose(A_tilde);
      const AtW = mulMat(At, Psi_inv);
      const infoM = mulMat(AtW, A_tilde);
      const Lambda_solo = addMat(Lambda_0, infoM);
      const soloCovBob = inv2x2(Lambda_solo);
      const soloBobFrame = mulMat(soloCovBob, mulMat(AtW, obs.Hc));
      const solo = mulMat(anchorToPhysical, soloBobFrame);
      const soloErrCov = mulMat(
        mulMat(anchorToPhysical, soloCovBob),
        transpose(anchorToPhysical)
      );

      return {
        m,
        short: obs.short,
        name: obs.name,
        note: obs.note,
        color: obs.color,
        A_tilde,
        L_m,
        P_hat: calibrated[m].P_hat,
        Psi_hat: calibrated[m].Psi_hat,
        Psi_inv,
        infoM,
        AtW,
        raw,
        glasses,
        solo,
        glassesErrCov,
        soloErrCov,
        rmsRaw: rmsDistance2D(raw, targetReality),
        rmsGlasses: rmsDistance2D(glasses, targetReality),
        rmsSolo: rmsDistance2D(solo, targetReality)
      };
    });

    // 3. Stage D: Precision-Weighted Fusion across activeMask subset O (Equation 4!)
    const mask = opts.activeMask.some(Boolean) ? opts.activeMask : [true, true, true];
    let Lambda_O = cloneMat(Lambda_0);
    let rhs_O = zeros(2, N);
    const activeNames = [];
    perObserver.forEach((po, m) => {
      if (!mask[m]) return;
      Lambda_O = addMat(Lambda_O, po.infoM);
      rhs_O = addMat(rhs_O, mulMat(po.AtW, observers[m].Hc));
      activeNames.push(po.short);
    });
    const fusedCovBob = inv2x2(Lambda_O);
    const fusedBobFrame = mulMat(fusedCovBob, rhs_O);
    const fused = mulMat(anchorToPhysical, fusedBobFrame);
    const fusedErrCov = mulMat(
      mulMat(anchorToPhysical, fusedCovBob),
      transpose(anchorToPhysical)
    );

    return {
      preset,
      options: Object.assign({}, opts, { activeMask: mask }),
      N,
      S,
      targetReality,
      observers,
      perObserver,
      fused,
      fusedErrCov,
      activeNames,
      rmsFused: rmsDistance2D(fused, targetReality)
    };
  }

  /**
   * Compute 2D SVG polygon points for the 1-sigma covariance ellipse { x : (x - c)^T Cov^{-1} (x - c) = 1 }
   * using ONLY elementary trig + 2x2 inverse (no eigenvalue solver needed!).
   */
  function covarianceEllipsePoints(Cov, center, steps) {
    const inv = inv2x2(regularizeSPD2x2(Cov, 1e-4));
    if (!inv) return [];
    const num = steps || 48;
    const pts = [];
    for (let k = 0; k < num; k++) {
      const th = (2 * Math.PI * k) / num;
      const ux = Math.cos(th);
      const uy = Math.sin(th);
      const quad =
        ux * (inv[0][0] * ux + inv[0][1] * uy) +
        uy * (inv[1][0] * ux + inv[1][1] * uy);
      const r = quad > 1e-9 ? 1 / Math.sqrt(quad) : 0;
      pts.push([center[0] + r * ux, center[1] + r * uy]);
    }
    return pts;
  }

  function toFraction(x) {
    const v = cleanZero(x);
    if (Number.isInteger(v)) return String(v);
    for (const den of [2, 3, 4, 6, 8, 12]) {
      const num = v * den;
      if (Math.abs(num - Math.round(num)) < 1e-9) {
        const n = Math.round(num);
        const g = gcd(Math.abs(n), den);
        return `${n / g}/${den / g}`;
      }
    }
    return Number(v.toFixed(2)).toString();
  }

  function gcd(a, b) {
    while (b) {
      const t = a % b;
      a = b;
      b = t;
    }
    return a || 1;
  }

  return {
    cleanZero,
    zeros,
    transpose,
    addMat,
    subMat,
    scaleMat,
    mulMat,
    det2x2,
    inv2x2,
    regularizeSPD2x2,
    rowMeans,
    centerRows,
    sampleCov,
    rmsDistance2D,
    buildScenario,
    recoverTarget,
    twoObserverSeesaw,
    buildCorrectiveGlasses,
    REAL_WORLD_PRESETS,
    runStep5Pipeline,
    covarianceEllipsePoints,
    toFraction
  };
});
