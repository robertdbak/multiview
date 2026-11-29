/**
 * matrix-mul-viz v1.0.0 — Browser <script> & UMD Bundle
 * Generated from src/matrix-mul-viz.js (zero dependencies, works over file://)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    var api = factory();
    root.MatrixMulViz = api.MatrixMulViz;
    root.createMatrixMulViz = api.createMatrixMulViz;
    root.renderMatrixMulSVG = api.renderMatrixMulSVG;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this, function () {
  'use strict';

/**
 * matrix-mul-viz
 * Zero-dependency 2D Matrix Multiplication Visualiser (SVG + Interactive Controller)
 *
 * Supports three complementary pedagogical views:
 *   1. 'falk'       — Aligned Row × Column Falk Scheme with pairing pivots & partial sums
 *   2. 'outer'      — Column × Row Rank-1 Outer-Product Decomposition & Accumulator
 *   3. 'geometry2d' — 2D Linear Transformation Plane (basis î, ĵ, intermediate B, composite A·B)
 */

const VALID_MODES = ['falk', 'outer', 'geometry2d'];

const LAYER_COLORS = [
  { stroke: '#2563eb', fill: '#dbeafe', soft: '#eff6ff', text: '#1d4ed8' },
  { stroke: '#d97706', fill: '#fef3c7', soft: '#fffbeb', text: '#b45309' },
  { stroke: '#059669', fill: '#d1fae5', soft: '#ecfdf5', text: '#047857' },
  { stroke: '#db2777', fill: '#fce7f3', soft: '#fdf2f8', text: '#be185d' },
  { stroke: '#7c3aed', fill: '#ede9fe', soft: '#f5f3ff', text: '#6d28d9' },
  { stroke: '#0891b2', fill: '#cffafe', soft: '#ecfeff', text: '#0e7490' }
];

const THEMES = {
  light: {
    bg: '#ffffff',
    panelBg: '#f8fafc',
    cardBg: '#ffffff',
    border: '#cbd5e1',
    subtleBorder: '#e2e8f0',
    text: '#0f172a',
    mutedText: '#475569',
    dimText: '#94a3b8',
    bracket: '#334155',
    cellBg: '#f8fafc',
    cellBorder: '#cbd5e1',
    accentA: '#0d9488',
    accentASoft: '#f0fdfa',
    accentAFill: '#ccfbf1',
    accentB: '#4f46e5',
    accentBSoft: '#eef2ff',
    accentBFill: '#e0e7ff',
    accentC: '#d97706',
    accentCSoft: '#fffbeb',
    accentCFill: '#fef3c7',
    activeStep: '#e11d48',
    activeStepFill: '#ffe4e6',
    doneStep: '#0284c7',
    doneStepFill: '#e0f2fe',
    posRgb: [14, 165, 233],
    negRgb: [244, 63, 94],
    gridMinor: '#f1f5f9',
    gridMajor: '#e2e8f0',
    axis: '#64748b',
    iHat: '#16a34a',
    jHat: '#dc2626'
  },
  dark: {
    bg: '#0f172a',
    panelBg: '#1e293b',
    cardBg: '#1e293b',
    border: '#475569',
    subtleBorder: '#334155',
    text: '#f8fafc',
    mutedText: '#cbd5e1',
    dimText: '#64748b',
    bracket: '#cbd5e1',
    cellBg: '#1e293b',
    cellBorder: '#334155',
    accentA: '#2dd4bf',
    accentASoft: '#134e4a',
    accentAFill: '#115e59',
    accentB: '#818cf8',
    accentBSoft: '#1e1b4b',
    accentBFill: '#312e81',
    accentC: '#fbbf24',
    accentCSoft: '#451a03',
    accentCFill: '#78350f',
    activeStep: '#fb7185',
    activeStepFill: '#881337',
    doneStep: '#38bdf8',
    doneStepFill: '#0c4a6e',
    posRgb: [56, 189, 248],
    negRgb: [251, 113, 133],
    gridMinor: '#1e293b',
    gridMajor: '#334155',
    axis: '#94a3b8',
    iHat: '#4ade80',
    jHat: '#f87171'
  }
};

const PRESETS = {
  rectangular: {
    id: 'rectangular',
    name: 'Rectangular (3×4 · 4×2)',
    description: 'Non-square inner contraction: a 3×4 matrix times a 4×2 matrix produces a 3×2 result across k = 4 steps.',
    recommendedMode: 'falk',
    A: [
      [2, -1, 0, 3],
      [1, 4, -2, 1],
      [-3, 0, 2, 2]
    ],
    B: [
      [3, -1],
      [2, 4],
      [-1, 5],
      [1, -2]
    ]
  },
  rotationShear: {
    id: 'rotationShear',
    name: '2×2 Rotation · Shear',
    description: 'First shears space horizontally via B, then rotates 90° counterclockwise via A. Preserves unit area (det = 1).',
    recommendedMode: 'geometry2d',
    A: [
      [0, -1],
      [1, 0]
    ],
    B: [
      [1, 1],
      [0, 1]
    ]
  },
  rank1Outer: {
    id: 'rank1Outer',
    name: 'Rank-1 Outer Product (3×1 · 1×3)',
    description: 'A single column vector times a single row vector expands into a 3×3 rank-1 matrix where every row is a multiple of B.',
    recommendedMode: 'outer',
    A: [
      [2],
      [-1],
      [3]
    ],
    B: [
      [1, 4, -2]
    ]
  },
  outerSum: {
    id: 'outerSum',
    name: 'Two-Layer Outer Sum (3×2 · 2×3)',
    description: 'Decomposes C into the sum of k = 2 rank-1 outer-product layers: col₁(A)·row₁(B) + col₂(A)·row₂(B).',
    recommendedMode: 'outer',
    A: [
      [1, 2],
      [-1, 1],
      [2, 0]
    ],
    B: [
      [3, -1, 2],
      [1, 2, -1]
    ]
  },
  projection: {
    id: 'projection',
    name: 'Orthogonal Projection (2×2)',
    description: 'Projects 2D vectors orthogonally onto the diagonal line y = x. Singular matrix (det(A) = 0) collapses area to zero.',
    recommendedMode: 'geometry2d',
    numberFormat: 'fraction',
    A: [
      [0.5, 0.5],
      [0.5, 0.5]
    ],
    B: [
      [2, -1, 1],
      [0, 3, 2]
    ]
  },
  identityReflection: {
    id: 'identityReflection',
    name: 'Reflection · Scaling (2×2)',
    description: 'Scales x by 1.5 and y by 0.5 in B, then reflects across the x-axis via A (reversing orientation, det < 0).',
    recommendedMode: 'geometry2d',
    A: [
      [1, 0],
      [0, -1]
    ],
    B: [
      [1.5, 0],
      [0, 0.5]
    ]
  }
};

/* ========================================================================== *
 * 1. Validation & Pure Linear Algebra Engine                                  *
 * ========================================================================== */

function normalizeZero(x) {
  return x === 0 ? 0 : x;
}

function cleanFloatNoise(x) {
  if (x === 0) return 0;
  const rounded = Math.round(x);
  if (Math.abs(x - rounded) < 1e-12 && Math.abs(rounded) <= Number.MAX_SAFE_INTEGER) {
    return normalizeZero(rounded);
  }
  return normalizeZero(Number(x.toPrecision(13)));
}

function validateSingleMatrix(M, name) {
  if (!Array.isArray(M) || M.length === 0) {
    throw new TypeError(`Matrix ${name} must be a non-empty 2D array of finite numbers.`);
  }
  const rows = M.length;
  if (!Array.isArray(M[0]) || M[0].length === 0) {
    throw new TypeError(`Matrix ${name} row 0 must be a non-empty array of finite numbers.`);
  }
  const cols = M[0].length;
  for (let i = 0; i < rows; i++) {
    const row = M[i];
    if (!Array.isArray(row)) {
      throw new TypeError(`Matrix ${name} row ${i} must be an array.`);
    }
    if (row.length !== cols) {
      throw new RangeError(
        `Matrix ${name} has ragged rows: row 0 has ${cols} column(s), but row ${i} has ${row.length} column(s).`
      );
    }
    for (let j = 0; j < cols; j++) {
      const val = row[j];
      if (typeof val !== 'number' || !Number.isFinite(val)) {
        throw new TypeError(
          `Matrix ${name}[${i}][${j}] must be a finite number (received ${typeof val === 'number' ? String(val) : typeof val}).`
        );
      }
    }
  }
  return { rows, cols };
}

/**
 * Validates matrices A (m × k) and B (k × n) for multiplication A * B.
 * Returns { m, k, n } or throws a descriptive Error.
 */
function validateMatrices(A, B) {
  const shapeA = validateSingleMatrix(A, 'A');
  const shapeB = validateSingleMatrix(B, 'B');
  if (shapeA.cols !== shapeB.rows) {
    throw new RangeError(
      `Dimension mismatch: cannot multiply A (${shapeA.rows}×${shapeA.cols}) by B (${shapeB.rows}×${shapeB.cols}); ` +
        `columns of A (${shapeA.cols}) must equal rows of B (${shapeB.rows}).`
    );
  }
  return { m: shapeA.rows, k: shapeA.cols, n: shapeB.cols };
}

function cloneMatrix(M) {
  return M.map((row) => row.map((v) => normalizeZero(v)));
}

/**
 * Computes C = A * B (m × n) after validating dimensions and entries.
 */
function multiplyMatrices(A, B) {
  const { m, k, n } = validateMatrices(A, B);
  const C = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < k; p++) {
        sum += A[i][p] * B[p][j];
      }
      C[i][j] = normalizeZero(sum);
    }
  }
  return C;
}

/**
 * Computes the k rank-1 outer-product matrices L_p = col_p(A) * row_p(B).
 */
function computeOuterProducts(A, B) {
  const { m, k, n } = validateMatrices(A, B);
  const layers = [];
  for (let p = 0; p < k; p++) {
    const colA = [];
    for (let i = 0; i < m; i++) colA.push(normalizeZero(A[i][p]));
    const rowB = B[p].map((v) => normalizeZero(v));
    const matrix = Array.from({ length: m }, (_, i) =>
      Array.from({ length: n }, (__, j) => normalizeZero(A[i][p] * B[p][j]))
    );
    layers.push({ index: p, colA, rowB, matrix });
  }
  return layers;
}

/**
 * Returns true whenever A is 2 × 2 and B is 2 × n (n >= 1).
 */
function isGeometry2DSupported(A, B) {
  try {
    const { m, k } = validateMatrices(A, B);
    return m === 2 && k === 2;
  } catch {
    return false;
  }
}

function det2x2(M) {
  return cleanFloatNoise(M[0][0] * M[1][1] - M[0][1] * M[1][0]);
}

/* ========================================================================== *
 * 2. Numeric / Rational Formatting & Escaping                                 *
 * ========================================================================== */

/**
 * Continued-fraction rational approximation within tolerance.
 */
function toFraction(value, maxDenominator = 1000, tolerance = 1e-9) {
  const v = normalizeZero(value);
  if (Number.isInteger(v)) return { num: v, den: 1 };
  const sign = v < 0 ? -1 : 1;
  const abs = Math.abs(v);

  let h1 = 1, h2 = 0;
  let k1 = 0, k2 = 1;
  let b = abs;

  for (let iter = 0; iter < 24; iter++) {
    const a = Math.floor(b);
    const h = a * h1 + h2;
    const k = a * k1 + k2;
    if (k > maxDenominator) break;
    h2 = h1; h1 = h;
    k2 = k1; k1 = k;
    if (Math.abs(abs - h1 / k1) <= tolerance) {
      return { num: sign * h1, den: k1 };
    }
    const rem = b - a;
    if (rem < 1e-12) break;
    b = 1 / rem;
  }
  if (k1 > 0 && Math.abs(abs - h1 / k1) <= 1e-6) {
    return { num: sign * h1, den: k1 };
  }
  return null;
}

/**
 * Formats a number using 'auto', 'fraction'/'rational', 'fixed', or a custom formatter.
 */
function formatNumber(value, options = {}) {
  if (typeof options === 'function') {
    return String(options(normalizeZero(value)));
  }
  if (typeof options.formatter === 'function') {
    return String(options.formatter(normalizeZero(value)));
  }
  const mode = options.numberFormat || 'auto';
  const precision = typeof options.precision === 'number' ? options.precision : 2;
  const v = cleanFloatNoise(value);

  if (mode === 'fixed') {
    const s = v.toFixed(precision);
    return s === '-0.' + '0'.repeat(precision) || Number(s) === 0
      ? (0).toFixed(precision)
      : s;
  }

  if (mode === 'fraction' || mode === 'rational') {
    if (Number.isInteger(v)) return String(v);
    const frac = toFraction(v, options.maxDenominator || 1000);
    if (frac) {
      return frac.den === 1 ? String(frac.num) : `${frac.num}/${frac.den}`;
    }
  }

  // 'auto' mode
  if (Number.isInteger(v)) return String(v);
  const abs = Math.abs(v);
  if ((abs >= 1e6 || (abs > 0 && abs < 1e-4))) {
    return v.toExponential(2);
  }
  const rounded = Number(v.toFixed(Math.max(precision, 4)));
  return String(normalizeZero(rounded));
}

/**
 * Parses numeric user input including simple rational expressions like "-3/4".
 */
function parseNumericInput(raw) {
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? normalizeZero(raw) : NaN;
  }
  const str = String(raw).trim();
  if (!str) return NaN;
  if (/^[+-]?\d+\s*\/\s*[+-]?\d+$/.test(str)) {
    const [nStr, dStr] = str.split('/');
    const num = Number(nStr.trim());
    const den = Number(dStr.trim());
    if (den === 0 || !Number.isFinite(num) || !Number.isFinite(den)) return NaN;
    return normalizeZero(num / den);
  }
  const parsed = Number(str);
  return Number.isFinite(parsed) ? normalizeZero(parsed) : NaN;
}

function escapeXML(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

/* ========================================================================== *
 * 3. Shared SVG Primitives                                                    *
 * ========================================================================== */

function maxMatrixAbs(matrices) {
  let maxVal = 0;
  for (const M of matrices) {
    for (const row of M) {
      for (const v of row) {
        const a = Math.abs(v);
        if (a > maxVal) maxVal = a;
      }
    }
  }
  return maxVal;
}

function maxFormattedLength(matrices, fmtOpts) {
  let maxLen = 1;
  for (const M of matrices) {
    for (const row of M) {
      for (const v of row) {
        const len = formatNumber(v, fmtOpts).length;
        if (len > maxLen) maxLen = len;
      }
    }
  }
  return maxLen;
}

function computeHeatFill(val, maxAbs, theme, shading) {
  if (!shading || maxAbs === 0 || Math.abs(val) < 1e-14) {
    return theme.cellBg;
  }
  const ratio = Math.min(1, Math.abs(val) / maxAbs);
  const alpha = (0.07 + 0.27 * ratio).toFixed(3);
  const [r, g, b] = val > 0 ? theme.posRgb : theme.negRgb;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function renderMatrixBracketPath(x, y, w, h, stroke, strokeWidth = 2.2, arm = 9) {
  const rx = x + w;
  const by = y + h;
  return (
    `<path d="M ${x + arm} ${y} L ${x} ${y} L ${x} ${by} L ${x + arm} ${by}" ` +
    `fill="none" stroke="${stroke}" stroke-width="${strokeWidth}" stroke-linecap="round" stroke-linejoin="round"/>` +
    `<path d="M ${rx - arm} ${y} L ${rx} ${y} L ${rx} ${by} L ${rx - arm} ${by}" ` +
    `fill="none" stroke="${stroke}" stroke-width="${strokeWidth}" stroke-linecap="round" stroke-linejoin="round"/>`
  );
}

function buildSVGDefs(theme) {
  return `<defs>
    <marker id="mmv-arrow-active" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${theme.activeStep}"/>
    </marker>
    <marker id="mmv-arrow-a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${theme.accentA}"/>
    </marker>
    <marker id="mmv-arrow-b" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${theme.accentB}"/>
    </marker>
    <marker id="mmv-arrow-c" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${theme.accentC}"/>
    </marker>
    <marker id="mmv-arrow-ihat" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${theme.iHat}"/>
    </marker>
    <marker id="mmv-arrow-jhat" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${theme.jHat}"/>
    </marker>
    <marker id="mmv-arrow-axis" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 2 L 10 5 L 0 8 z" fill="${theme.axis}"/>
    </marker>
  </defs>`;
}

function buildSVGStyle(theme) {
  return `<style>
    .mmv-svg { font-family: system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; user-select: none; }
    .mmv-mono { font-family: ui-monospace, 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; }
    .mmv-cell-group { cursor: pointer; transition: opacity 0.15s ease; }
    .mmv-cell-group:hover rect.mmv-cell-box { stroke-width: 2.3px; filter: brightness(0.97); }
    .mmv-layer-card { cursor: pointer; }
    .mmv-layer-card:hover > rect { stroke-width: 2.2px; }
    .mmv-geo-vec { cursor: pointer; }
  </style>`;
}

/* ========================================================================== *
 * 4A. Mode 1: 'falk' — Aligned Row × Column Falk Scheme                       *
 * ========================================================================== */

function renderFalkSVG(A, B, C, opts) {
  const { m, k, n, theme, shading, fmtOpts } = opts;
  const selRow = opts.selectedRow;
  const selCol = opts.selectedCol;
  const stepIdx = opts.stepIndex; // null or 0..k-1
  const hasSelection = selRow !== null && selCol !== null && selRow >= 0 && selRow < m && selCol >= 0 && selCol < n;
  const activeP = hasSelection && stepIdx !== null && stepIdx >= 0 && stepIdx < k ? stepIdx : null;

  const maxChars = maxFormattedLength([A, B, C], fmtOpts);
  const cellW = Math.max(54, Math.min(92, Math.round(maxChars * 9 + 22)));
  const cellH = 42;
  const gap = 6;
  const bPad = 8;

  const wA = k * cellW + (k - 1) * gap + 2 * bPad;
  const hA = m * cellH + (m - 1) * gap + 2 * bPad;
  const wB = n * cellW + (n - 1) * gap + 2 * bPad;
  const hB = k * cellH + (k - 1) * gap + 2 * bPad;

  const padX = 34;
  const headerH = 48;
  const alleyW = 68;
  const alleyH = 66;
  const breakdownH = 86;

  const xA = padX + 24;
  const xBC = xA + wA + alleyW;
  const yB = headerH + 34;
  const yAC = yB + hB + alleyH;

  const totalW = Math.max(560, xBC + wB + padX + 16);
  const breakdownY = yAC + hA + 28;
  const totalH = breakdownY + breakdownH + 22;

  const maxAbsAB = maxMatrixAbs([A, B]);
  const maxAbsC = maxMatrixAbs([C]);

  const cellAX = (p) => xA + bPad + p * (cellW + gap);
  const cellAY = (i) => yAC + bPad + i * (cellH + gap);
  const cellBX = (j) => xBC + bPad + j * (cellW + gap);
  const cellBY = (p) => yB + bPad + p * (cellH + gap);
  const cellCX = (j) => cellBX(j);
  const cellCY = (i) => cellAY(i);

  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" class="mmv-svg" data-mode="falk" viewBox="0 0 ${totalW} ${totalH}" width="100%" role="img" aria-label="Falk grid matrix multiplication A (${m}x${k}) times B (${k}x${n}) equals C (${m}x${n})">`
  );
  parts.push(buildSVGDefs(theme));
  parts.push(buildSVGStyle(theme));
  parts.push(`<rect x="0" y="0" width="${totalW}" height="${totalH}" rx="12" fill="${theme.bg}"/>`);

  // Header bar
  parts.push(
    `<text x="${padX}" y="30" font-size="15" font-weight="700" fill="${theme.text}">Falk Grid — Aligned Row × Column Dot Products</text>`
  );
  parts.push(
    `<text x="${totalW - padX}" y="30" text-anchor="end" class="mmv-mono" font-size="12.5" fill="${theme.mutedText}">A(${m}×${k}) · B(${k}×${n}) = C(${m}×${n})</text>`
  );
  parts.push(
    `<line x1="${padX}" y1="42" x2="${totalW - padX}" y2="42" stroke="${theme.subtleBorder}" stroke-width="1"/>`
  );

  // Highlighted row/column lane bands
  if (hasSelection) {
    const ry = cellAY(selRow) - 3;
    const cx = cellBX(selCol) - 3;
    parts.push(
      `<rect x="${xA + 2}" y="${ry}" width="${xBC + wB - xA - 4}" height="${cellH + 6}" rx="8" fill="${theme.accentASoft}" opacity="0.72"/>`
    );
    parts.push(
      `<rect x="${cx}" y="${yB + 2}" width="${cellW + 6}" height="${yAC + hA - yB - 4}" rx="8" fill="${theme.accentBSoft}" opacity="0.72"/>`
    );
  }

  // Upper-left Falk intersection zone: k diagonal pivot nodes showing inner dimension alignment
  const falkBoxX = xA;
  const falkBoxY = yB;
  parts.push(
    `<rect x="${falkBoxX}" y="${falkBoxY}" width="${wA}" height="${hB}" rx="10" fill="${theme.panelBg}" stroke="${theme.subtleBorder}" stroke-dasharray="4 4"/>`
  );
  parts.push(
    `<text x="${falkBoxX + 10}" y="${falkBoxY - 10}" font-size="11" font-weight="600" fill="${theme.dimText}">Inner index p = 1..${k}</text>`
  );

  for (let p = 0; p < k; p++) {
    const px = cellAX(p) + cellW / 2;
    const py = cellBY(p) + cellH / 2;
    const isCurrP = activeP === p;
    const isDoneP = activeP !== null && p < activeP;
    const r = isCurrP ? 9 : 5;
    const fill = isCurrP ? theme.activeStep : isDoneP ? theme.doneStep : theme.border;
    parts.push(`<circle cx="${px}" cy="${py}" r="${r}" fill="${fill}" opacity="${isCurrP ? '1' : '0.65'}"/>`);
    if (!isCurrP) {
      parts.push(
        `<text x="${px}" y="${py - 8}" text-anchor="middle" class="mmv-mono" font-size="9.5" fill="${theme.dimText}">p=${p + 1}</text>`
      );
    }
  }

  // Active guide lines & pairing connector
  if (hasSelection) {
    const targetCX = cellCX(selCol) + cellW / 2;
    const targetCY = cellCY(selRow) + cellH / 2;
    const rowRightA = xA + wA + 4;
    const colBottomB = yB + hB + 4;

    // Alley flow arrows into C[selRow][selCol]
    parts.push(
      `<line x1="${rowRightA}" y1="${targetCY}" x2="${cellCX(selCol) - 6}" y2="${targetCY}" stroke="${theme.accentA}" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#mmv-arrow-a)"/>`
    );
    parts.push(
      `<line x1="${targetCX}" y1="${colBottomB}" x2="${targetCX}" y2="${cellCY(selRow) - 6}" stroke="${theme.accentB}" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#mmv-arrow-b)"/>`
    );

    if (activeP !== null) {
      const ax = cellAX(activeP) + cellW / 2;
      const ay = cellAY(selRow) + cellH / 2;
      const bx = cellBX(selCol) + cellW / 2;
      const by = cellBY(activeP) + cellH / 2;
      const pivotX = ax;
      const pivotY = by;

      // Orthogonal L-guide through Falk pivot (ax, by)
      parts.push(
        `<path d="M ${ax} ${cellAY(selRow)} L ${pivotX} ${pivotY} L ${cellBX(selCol)} ${by}" fill="none" stroke="${theme.activeStep}" stroke-width="2.2" stroke-dasharray="5 3"/>`
      );

      // Product pill at Falk pivot (or offset cleanly so it stays inside canvas)
      const aVal = A[selRow][activeP];
      const bVal = B[activeP][selCol];
      const prod = normalizeZero(aVal * bVal);
      const pillLabel = `${formatNumber(aVal, fmtOpts)} × ${formatNumber(bVal, fmtOpts)} = ${formatNumber(prod, fmtOpts)}`;
      const pillW = Math.max(86, pillLabel.length * 7.4 + 18);
      const clampedPivotX = Math.max(falkBoxX + pillW / 2 + 4, Math.min(falkBoxX + wA - pillW / 2 - 4, pivotX));
      parts.push(
        `<g class="mmv-pivot-badge">` +
          `<rect x="${clampedPivotX - pillW / 2}" y="${pivotY - 13}" width="${pillW}" height="26" rx="13" fill="${theme.activeStep}" stroke="${theme.bg}" stroke-width="1.5"/>` +
          `<text x="${clampedPivotX}" y="${pivotY + 4}" text-anchor="middle" class="mmv-mono" font-size="11.5" font-weight="700" fill="#ffffff">${escapeXML(pillLabel)}</text>` +
        `</g>`
      );
    }
  }

  // Matrix labels & index headers
  parts.push(
    `<text x="${xA + wA / 2}" y="${yAC - 14}" text-anchor="middle" font-size="13" font-weight="700" fill="${theme.accentA}">Matrix A (${m}×${k})</text>`
  );
  parts.push(
    `<text x="${xBC + wB / 2}" y="${yB - 14}" text-anchor="middle" font-size="13" font-weight="700" fill="${theme.accentB}">Matrix B (${k}×${n})</text>`
  );
  parts.push(
    `<text x="${xBC + wB / 2}" y="${yAC - 14}" text-anchor="middle" font-size="13" font-weight="700" fill="${theme.accentC}">Product C = A · B (${m}×${n})</text>`
  );

  // Row indices left of A
  for (let i = 0; i < m; i++) {
    const isSel = hasSelection && selRow === i;
    parts.push(
      `<text x="${xA - 10}" y="${cellAY(i) + cellH / 2 + 4}" text-anchor="end" class="mmv-mono" font-size="11" font-weight="${isSel ? '700' : '400'}" fill="${isSel ? theme.accentA : theme.dimText}">r${i + 1}</text>`
    );
  }
  // Col indices above B
  for (let j = 0; j < n; j++) {
    const isSel = hasSelection && selCol === j;
    parts.push(
      `<text x="${cellBX(j) + cellW / 2}" y="${yB - 2}" text-anchor="middle" class="mmv-mono" font-size="10.5" font-weight="${isSel ? '700' : '400'}" fill="${isSel ? theme.accentB : theme.dimText}">c${j + 1}</text>`
    );
  }

  // Render Matrix A cells
  parts.push(`<g data-matrix-group="A">`);
  parts.push(renderMatrixBracketPath(xA, yAC, wA, hA, theme.accentA));
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const x = cellAX(p);
      const y = cellAY(i);
      const val = A[i][p];
      const inRow = hasSelection && selRow === i;
      const isCurr = inRow && activeP === p;
      const isDone = inRow && activeP !== null && p < activeP;

      let fill = computeHeatFill(val, maxAbsAB, theme, shading);
      let stroke = theme.cellBorder;
      let sw = 1.2;
      if (isCurr) {
        fill = theme.activeStepFill;
        stroke = theme.activeStep;
        sw = 2.6;
      } else if (isDone) {
        fill = theme.doneStepFill;
        stroke = theme.doneStep;
        sw = 1.8;
      } else if (inRow) {
        stroke = theme.accentA;
        sw = 1.8;
      }
      const opacity = hasSelection && !inRow ? '0.68' : '1';
      const txt = escapeXML(formatNumber(val, fmtOpts));

      parts.push(
        `<g class="mmv-cell-group" data-cell-matrix="A" data-row="${i}" data-col="${p}" opacity="${opacity}">` +
          `<title>A[${i + 1},${p + 1}] = ${txt} (double-click to edit)</title>` +
          `<rect class="mmv-cell-box" x="${x}" y="${y}" width="${cellW}" height="${cellH}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>` +
          `<text x="${x + cellW / 2}" y="${y + cellH / 2 + 5}" text-anchor="middle" class="mmv-mono" font-size="13.5" font-weight="${isCurr || inRow ? '700' : '500'}" fill="${theme.text}">${txt}</text>` +
        `</g>`
      );
    }
  }
  parts.push(`</g>`);

  // Render Matrix B cells
  parts.push(`<g data-matrix-group="B">`);
  parts.push(renderMatrixBracketPath(xBC, yB, wB, hB, theme.accentB));
  for (let p = 0; p < k; p++) {
    for (let j = 0; j < n; j++) {
      const x = cellBX(j);
      const y = cellBY(p);
      const val = B[p][j];
      const inCol = hasSelection && selCol === j;
      const isCurr = inCol && activeP === p;
      const isDone = inCol && activeP !== null && p < activeP;

      let fill = computeHeatFill(val, maxAbsAB, theme, shading);
      let stroke = theme.cellBorder;
      let sw = 1.2;
      if (isCurr) {
        fill = theme.activeStepFill;
        stroke = theme.activeStep;
        sw = 2.6;
      } else if (isDone) {
        fill = theme.doneStepFill;
        stroke = theme.doneStep;
        sw = 1.8;
      } else if (inCol) {
        stroke = theme.accentB;
        sw = 1.8;
      }
      const opacity = hasSelection && !inCol ? '0.68' : '1';
      const txt = escapeXML(formatNumber(val, fmtOpts));

      parts.push(
        `<g class="mmv-cell-group" data-cell-matrix="B" data-row="${p}" data-col="${j}" opacity="${opacity}">` +
          `<title>B[${p + 1},${j + 1}] = ${txt} (double-click to edit)</title>` +
          `<rect class="mmv-cell-box" x="${x}" y="${y}" width="${cellW}" height="${cellH}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>` +
          `<text x="${x + cellW / 2}" y="${y + cellH / 2 + 5}" text-anchor="middle" class="mmv-mono" font-size="13.5" font-weight="${isCurr || inCol ? '700' : '500'}" fill="${theme.text}">${txt}</text>` +
        `</g>`
      );
    }
  }
  parts.push(`</g>`);

  // Precompute partial sum if activeP !== null
  let partialSum = 0;
  if (hasSelection && activeP !== null) {
    for (let q = 0; q <= activeP; q++) {
      partialSum += A[selRow][q] * B[q][selCol];
    }
    partialSum = normalizeZero(partialSum);
  }

  // Render Matrix C cells
  parts.push(`<g data-matrix-group="C">`);
  parts.push(renderMatrixBracketPath(xBC, yAC, wB, hA, theme.accentC));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      const x = cellCX(j);
      const y = cellCY(i);
      const finalVal = C[i][j];
      const isTarget = hasSelection && selRow === i && selCol === j;
      const showPartial = isTarget && activeP !== null && activeP < k - 1;
      const shownVal = showPartial ? partialSum : finalVal;

      let fill = computeHeatFill(finalVal, maxAbsC, theme, shading);
      let stroke = theme.cellBorder;
      let sw = 1.2;
      if (isTarget) {
        fill = theme.accentCFill;
        stroke = theme.accentC;
        sw = 2.8;
      }

      const mainTxt = escapeXML(formatNumber(shownVal, fmtOpts));
      parts.push(
        `<g class="mmv-cell-group" data-cell-matrix="C" data-row="${i}" data-col="${j}">` +
          `<title>C[${i + 1},${j + 1}] = ${escapeXML(formatNumber(finalVal, fmtOpts))} (click to inspect dot product)</title>` +
          `<rect class="mmv-cell-box" x="${x}" y="${y}" width="${cellW}" height="${cellH}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`
      );
      if (showPartial) {
        parts.push(
          `<text x="${x + cellW / 2}" y="${y + 19}" text-anchor="middle" class="mmv-mono" font-size="13" font-weight="700" fill="${theme.activeStep}">${mainTxt}</text>` +
          `<text x="${x + cellW / 2}" y="${y + 34}" text-anchor="middle" class="mmv-mono" font-size="9.5" fill="${theme.mutedText}">∑₁..${activeP + 1} (=${escapeXML(formatNumber(finalVal, fmtOpts))})</text>`
        );
      } else {
        parts.push(
          `<text x="${x + cellW / 2}" y="${y + cellH / 2 + 5}" text-anchor="middle" class="mmv-mono" font-size="13.5" font-weight="${isTarget ? '800' : '600'}" fill="${theme.text}">${mainTxt}</text>`
        );
      }
      parts.push(`</g>`);
    }
  }
  parts.push(`</g>`);

  // Arithmetic Breakdown Panel
  const bx = padX;
  const bw = totalW - 2 * padX;
  parts.push(
    `<rect x="${bx}" y="${breakdownY}" width="${bw}" height="${breakdownH}" rx="10" fill="${theme.panelBg}" stroke="${theme.border}" stroke-width="1.2"/>`
  );

  if (hasSelection) {
    const terms = [];
    for (let q = 0; q < k; q++) {
      const aStr = formatNumber(A[selRow][q], fmtOpts);
      const bStr = formatNumber(B[q][selCol], fmtOpts);
      const tag = activeP === q ? `[${aStr}·${bStr}]` : `(${aStr}·${bStr})`;
      terms.push(tag);
    }
    const finalStr = formatNumber(C[selRow][selCol], fmtOpts);
    const exprStr = `C[${selRow + 1},${selCol + 1}] = ${terms.join(' + ')} = ${finalStr}`;

    let stepSub = `Full dot product of row ${selRow + 1} of A and col ${selCol + 1} of B (${k} term${k === 1 ? '' : 's'})`;
    if (activeP !== null) {
      const aV = formatNumber(A[selRow][activeP], fmtOpts);
      const bV = formatNumber(B[activeP][selCol], fmtOpts);
      const prV = formatNumber(normalizeZero(A[selRow][activeP] * B[activeP][selCol]), fmtOpts);
      const psV = formatNumber(partialSum, fmtOpts);
      stepSub = `Step p = ${activeP + 1}/${k}: A[${selRow + 1},${activeP + 1}]·B[${activeP + 1},${selCol + 1}] = ${aV} × ${bV} = ${prV}   |   Partial sum = ${psV}   |   Final = ${finalStr}`;
    }

    parts.push(
      `<text x="${bx + 16}" y="${breakdownY + 26}" font-size="12" font-weight="700" fill="${theme.accentC}">${escapeXML(stepSub)}</text>`
    );
    const maxExprChars = Math.floor((bw - 32) / 7.2);
    const clippedExpr = exprStr.length > maxExprChars ? exprStr.slice(0, maxExprChars - 3) + '...' : exprStr;
    parts.push(
      `<text x="${bx + 16}" y="${breakdownY + 54}" class="mmv-mono" font-size="12.5" font-weight="600" fill="${theme.text}">${escapeXML(clippedExpr)}</text>`
    );
    parts.push(
      `<text x="${bx + 16}" y="${breakdownY + 73}" font-size="11" fill="${theme.dimText}">Tip: Click any cell in C (or A / B) to inspect its row × column pairing, or step through p = 1..${k}.</text>`
    );
  } else {
    parts.push(
      `<text x="${bx + 16}" y="${breakdownY + 34}" font-size="13" font-weight="600" fill="${theme.text}">C[i, j] = ∑_{p=1..${k}} A[i, p] · B[p, j]</text>` +
      `<text x="${bx + 16}" y="${breakdownY + 58}" font-size="12" fill="${theme.mutedText}">Select any cell C[i, j] or press Step / Play to trace row-by-column inner products.</text>`
    );
  }

  parts.push(`</svg>`);
  return parts.join('\n');
}

/* ========================================================================== *
 * 4B. Mode 2: 'outer' — Column × Row Outer-Product Sum                        *
 * ========================================================================== */

function renderOuterSVG(A, B, C, layers, opts) {
  const { m, k, n, theme, shading, fmtOpts } = opts;
  const activeLayer = opts.stepIndex !== null && opts.stepIndex >= 0 && opts.stepIndex < k ? opts.stepIndex : null;
  const selRow = opts.selectedRow !== null && opts.selectedRow >= 0 && opts.selectedRow < m ? opts.selectedRow : null;
  const selCol = opts.selectedCol !== null && opts.selectedCol >= 0 && opts.selectedCol < n ? opts.selectedCol : null;
  const hasCellSel = selRow !== null && selCol !== null;

  // Compute accumulated matrix up to activeLayer (or full C if activeLayer === null)
  const accum = Array.from({ length: m }, (_, i) =>
    Array.from({ length: n }, (__, j) => {
      if (activeLayer === null) return C[i][j];
      let s = 0;
      for (let q = 0; q <= activeLayer; q++) s += layers[q].matrix[i][j];
      return normalizeZero(s);
    })
  );

  const allMats = [A, B, C, ...layers.map((l) => l.matrix)];
  const maxChars = maxFormattedLength(allMats, fmtOpts);
  const topCellW = Math.max(46, Math.min(80, Math.round(maxChars * 8.2 + 18)));
  const topCellH = 34;
  const topGap = 5;
  const bPad = 7;

  const wA = k * topCellW + (k - 1) * topGap + 2 * bPad;
  const hA = m * topCellH + (m - 1) * topGap + 2 * bPad;
  const wB = n * topCellW + (n - 1) * topGap + 2 * bPad;
  const hB = k * topCellH + (k - 1) * topGap + 2 * bPad;
  const wC = wB;
  const hC = hA;

  // Mini layer card dimensions
  const miniW = Math.max(40, Math.min(68, Math.round(maxChars * 7.5 + 14)));
  const miniH = 30;
  const miniGap = 4;
  const cardInnerW = (1 + n) * miniW + n * miniGap + 34;
  const cardInnerH = (1 + m) * miniH + m * miniGap + 56;
  const cardGapX = 28;
  const cardGapY = 20;

  const padX = 28;
  const headerH = 48;
  const topSectionH = Math.max(hA, hB, hC) + 52;

  const colsPerRow = Math.max(1, Math.min(k, cardInnerW > 280 ? 2 : 3));
  const numCardRows = Math.ceil(k / colsPerRow);
  const cardsRowW = colsPerRow * cardInnerW + (colsPerRow - 1) * cardGapX;
  const topRowW = wA + wB + wC + 96;
  const totalW = Math.max(600, Math.max(topRowW, cardsRowW) + 2 * padX);

  const cardsStartY = headerH + topSectionH + 36;
  const cardsTotalH = numCardRows * cardInnerH + (numCardRows - 1) * cardGapY;
  const footerH = hasCellSel ? 54 : 36;
  const totalH = cardsStartY + cardsTotalH + footerH + 20;

  const maxAbs = maxMatrixAbs([C, ...layers.map((l) => l.matrix)]);

  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" class="mmv-svg" data-mode="outer" viewBox="0 0 ${totalW} ${totalH}" width="100%" role="img" aria-label="Outer product sum decomposition of A (${m}x${k}) times B (${k}x${n})">`
  );
  parts.push(buildSVGDefs(theme));
  parts.push(buildSVGStyle(theme));
  parts.push(`<rect x="0" y="0" width="${totalW}" height="${totalH}" rx="12" fill="${theme.bg}"/>`);

  // Header
  parts.push(
    `<text x="${padX}" y="30" font-size="15" font-weight="700" fill="${theme.text}">Column × Row Outer-Product Sum — Rank-1 Layer Decomposition</text>`
  );
  parts.push(
    `<text x="${totalW - padX}" y="30" text-anchor="end" class="mmv-mono" font-size="12" fill="${theme.mutedText}">A·B = ∑_{p=1..${k}} col_p(A) · row_p(B)</text>`
  );
  parts.push(`<line x1="${padX}" y1="42" x2="${totalW - padX}" y2="42" stroke="${theme.subtleBorder}"/>`);

  // Top section: A · B = Accumulator/C
  const topYCenter = headerH + 28 + Math.max(hA, hB, hC) / 2;
  const topStartX = padX + Math.max(0, (totalW - 2 * padX - topRowW) / 2);
  const xA = topStartX;
  const yA = topYCenter - hA / 2;
  const xB = xA + wA + 38;
  const yB = topYCenter - hB / 2;
  const xC = xB + wB + 48;
  const yC = topYCenter - hC / 2;

  // Labels & operators
  parts.push(
    `<text x="${xA + wA / 2}" y="${yA - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="${theme.accentA}">Columns of A (${m}×${k})</text>`
  );
  parts.push(
    `<text x="${xA + wA + 19}" y="${topYCenter + 6}" text-anchor="middle" font-size="20" font-weight="700" fill="${theme.mutedText}">·</text>`
  );
  parts.push(
    `<text x="${xB + wB / 2}" y="${yB - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="${theme.accentB}">Rows of B (${k}×${n})</text>`
  );
  parts.push(
    `<text x="${xB + wB + 24}" y="${topYCenter + 6}" text-anchor="middle" font-size="18" font-weight="700" fill="${theme.mutedText}">${activeLayer !== null && activeLayer < k - 1 ? '≈' : '='}</text>`
  );
  const accumTitle =
    activeLayer !== null
      ? `Partial Sum S_${activeLayer + 1} (Layers 1..${activeLayer + 1})`
      : `Final Sum C = L₁ + … + L_${k}`;
  parts.push(
    `<text x="${xC + wC / 2}" y="${yC - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="${theme.accentC}">${escapeXML(accumTitle)}</text>`
  );

  // Matrix A with color-coded columns
  parts.push(renderMatrixBracketPath(xA, yA, wA, hA, theme.bracket, 2));
  for (let p = 0; p < k; p++) {
    const pal = LAYER_COLORS[p % LAYER_COLORS.length];
    const colX = xA + bPad + p * (topCellW + topGap);
    const isAct = activeLayer === p;
    parts.push(
      `<rect x="${colX - 2}" y="${yA + bPad - 2}" width="${topCellW + 4}" height="${hA - 2 * bPad + 4}" rx="6" fill="${pal.soft}" stroke="${pal.stroke}" stroke-width="${isAct ? '2.4' : '1.1'}" opacity="${activeLayer !== null && !isAct ? '0.45' : '0.95'}"/>`
    );
    for (let i = 0; i < m; i++) {
      const cy = yA + bPad + i * (topCellH + topGap);
      const txt = escapeXML(formatNumber(A[i][p], fmtOpts));
      parts.push(
        `<g class="mmv-cell-group" data-cell-matrix="A" data-row="${i}" data-col="${p}">` +
          `<rect class="mmv-cell-box" x="${colX}" y="${cy}" width="${topCellW}" height="${topCellH}" rx="4" fill="transparent" stroke="none"/>` +
          `<text x="${colX + topCellW / 2}" y="${cy + topCellH / 2 + 4.5}" text-anchor="middle" class="mmv-mono" font-size="12.5" font-weight="${isAct ? '700' : '500'}" fill="${theme.text}">${txt}</text>` +
        `</g>`
      );
    }
  }

  // Matrix B with color-coded rows
  parts.push(renderMatrixBracketPath(xB, yB, wB, hB, theme.bracket, 2));
  for (let p = 0; p < k; p++) {
    const pal = LAYER_COLORS[p % LAYER_COLORS.length];
    const rowY = yB + bPad + p * (topCellH + topGap);
    const isAct = activeLayer === p;
    parts.push(
      `<rect x="${xB + bPad - 2}" y="${rowY - 2}" width="${wB - 2 * bPad + 4}" height="${topCellH + 4}" rx="6" fill="${pal.soft}" stroke="${pal.stroke}" stroke-width="${isAct ? '2.4' : '1.1'}" opacity="${activeLayer !== null && !isAct ? '0.45' : '0.95'}"/>`
    );
    for (let j = 0; j < n; j++) {
      const cx = xB + bPad + j * (topCellW + topGap);
      const txt = escapeXML(formatNumber(B[p][j], fmtOpts));
      parts.push(
        `<g class="mmv-cell-group" data-cell-matrix="B" data-row="${p}" data-col="${j}">` +
          `<rect class="mmv-cell-box" x="${cx}" y="${rowY}" width="${topCellW}" height="${topCellH}" rx="4" fill="transparent" stroke="none"/>` +
          `<text x="${cx + topCellW / 2}" y="${rowY + topCellH / 2 + 4.5}" text-anchor="middle" class="mmv-mono" font-size="12.5" font-weight="${isAct ? '700' : '500'}" fill="${theme.text}">${txt}</text>` +
        `</g>`
      );
    }
  }

  // Accumulated Matrix S_p / C
  parts.push(renderMatrixBracketPath(xC, yC, wC, hC, theme.accentC, 2.2));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      const cx = xC + bPad + j * (topCellW + topGap);
      const cy = yC + bPad + i * (topCellH + topGap);
      const val = accum[i][j];
      const isSel = hasCellSel && selRow === i && selCol === j;
      const fill = isSel ? theme.accentCFill : computeHeatFill(val, maxAbs, theme, shading);
      const stroke = isSel ? theme.accentC : theme.cellBorder;
      const txt = escapeXML(formatNumber(val, fmtOpts));
      parts.push(
        `<g class="mmv-cell-group" data-cell-matrix="C" data-row="${i}" data-col="${j}">` +
          `<rect class="mmv-cell-box" x="${cx}" y="${cy}" width="${topCellW}" height="${topCellH}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="${isSel ? '2.4' : '1.1'}"/>` +
          `<text x="${cx + topCellW / 2}" y="${cy + topCellH / 2 + 4.5}" text-anchor="middle" class="mmv-mono" font-size="12.5" font-weight="${isSel ? '800' : '600'}" fill="${theme.text}">${txt}</text>` +
        `</g>`
      );
    }
  }

  // Divider label for rank-1 layer cards
  parts.push(
    `<text x="${padX}" y="${cardsStartY - 12}" font-size="12.5" font-weight="700" fill="${theme.mutedText}">Rank-1 Outer Product Layers (click any layer L_p to inspect accumulation):</text>`
  );

  // Layer Cards
  const cardsOriginX = padX + Math.max(0, (totalW - 2 * padX - cardsRowW) / 2);
  for (let p = 0; p < k; p++) {
    const layer = layers[p];
    const pal = LAYER_COLORS[p % LAYER_COLORS.length];
    const rIdx = Math.floor(p / colsPerRow);
    const cIdx = p % colsPerRow;
    const cardX = cardsOriginX + cIdx * (cardInnerW + cardGapX);
    const cardY = cardsStartY + rIdx * (cardInnerH + cardGapY);

    const isAct = activeLayer === p;
    const isFuture = activeLayer !== null && p > activeLayer;
    const cardOpacity = isFuture ? '0.45' : '1';
    const cardStroke = isAct ? pal.stroke : theme.border;
    const cardSW = isAct ? '2.6' : '1.2';

    parts.push(`<g class="mmv-layer-card" data-outer-layer="${p}" opacity="${cardOpacity}">`);
    parts.push(
      `<rect x="${cardX}" y="${cardY}" width="${cardInnerW}" height="${cardInnerH}" rx="10" fill="${theme.cardBg}" stroke="${cardStroke}" stroke-width="${cardSW}"/>`
    );
    parts.push(
      `<rect x="${cardX}" y="${cardY}" width="${cardInnerW}" height="28" rx="10" fill="${pal.fill}" opacity="0.85"/>` +
      `<text x="${cardX + 12}" y="${cardY + 18}" font-size="11.5" font-weight="700" fill="${pal.text}">Layer L_${p + 1} = col_${p + 1}(A) · row_${p + 1}(B)</text>`
    );

    const mx0 = cardX + 14;
    const my0 = cardY + 38;
    const matX0 = mx0 + miniW + 10;
    const matY0 = my0 + miniH + 10;

    // Mini row_p(B) above L_p
    for (let j = 0; j < n; j++) {
      const rx = matX0 + j * (miniW + miniGap);
      const txt = escapeXML(formatNumber(layer.rowB[j], fmtOpts));
      parts.push(
        `<rect x="${rx}" y="${my0}" width="${miniW}" height="${miniH}" rx="4" fill="${pal.soft}" stroke="${pal.stroke}" stroke-width="1"/>` +
        `<text x="${rx + miniW / 2}" y="${my0 + miniH / 2 + 4}" text-anchor="middle" class="mmv-mono" font-size="11" font-weight="600" fill="${theme.text}">${txt}</text>`
      );
    }

    // Mini col_p(A) left of L_p
    for (let i = 0; i < m; i++) {
      const ry = matY0 + i * (miniH + miniGap);
      const txt = escapeXML(formatNumber(layer.colA[i], fmtOpts));
      parts.push(
        `<rect x="${mx0}" y="${ry}" width="${miniW}" height="${miniH}" rx="4" fill="${pal.soft}" stroke="${pal.stroke}" stroke-width="1"/>` +
        `<text x="${mx0 + miniW / 2}" y="${ry + miniH / 2 + 4}" text-anchor="middle" class="mmv-mono" font-size="11" font-weight="600" fill="${theme.text}">${txt}</text>`
      );
    }

    // Outer symbol ⊗ in corner
    parts.push(
      `<text x="${mx0 + miniW / 2}" y="${my0 + miniH / 2 + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="${pal.stroke}">⊗</text>`
    );

    // Rank-1 matrix L_p
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        const cx = matX0 + j * (miniW + miniGap);
        const cy = matY0 + i * (miniH + miniGap);
        const v = layer.matrix[i][j];
        const isCellTarget = hasCellSel && selRow === i && selCol === j;
        const cellFill = isCellTarget ? theme.accentCFill : computeHeatFill(v, maxAbs, theme, shading);
        const cellStroke = isCellTarget ? theme.accentC : theme.cellBorder;
        const txt = escapeXML(formatNumber(v, fmtOpts));
        parts.push(
          `<g class="mmv-cell-group" data-cell-matrix="C" data-row="${i}" data-col="${j}">` +
            `<rect class="mmv-cell-box" x="${cx}" y="${cy}" width="${miniW}" height="${miniH}" rx="4" fill="${cellFill}" stroke="${cellStroke}" stroke-width="${isCellTarget ? '2.2' : '1'}"/>` +
            `<text x="${cx + miniW / 2}" y="${cy + miniH / 2 + 4}" text-anchor="middle" class="mmv-mono" font-size="11" font-weight="${isCellTarget ? '700' : '500'}" fill="${theme.text}">${txt}</text>` +
          `</g>`
        );
      }
    }
    parts.push(`</g>`);

    // '+' badge between cards
    if (p < k - 1 && cIdx < colsPerRow - 1) {
      parts.push(
        `<text x="${cardX + cardInnerW + cardGapX / 2}" y="${cardY + cardInnerH / 2 + 6}" text-anchor="middle" font-size="18" font-weight="700" fill="${theme.mutedText}">+</text>`
      );
    }
  }

  // Footer breakdown across layers if a cell is selected
  const footY = cardsStartY + cardsTotalH + 22;
  if (hasCellSel) {
    const layerTerms = layers.map((l, p) => {
      const s = formatNumber(l.matrix[selRow][selCol], fmtOpts);
      return activeLayer === p ? `[${s}]` : s;
    });
    const sumTxt = formatNumber(C[selRow][selCol], fmtOpts);
    parts.push(
      `<text x="${padX}" y="${footY}" class="mmv-mono" font-size="12" font-weight="600" fill="${theme.text}">` +
        `Entry across layers: C[${selRow + 1},${selCol + 1}] = ${escapeXML(layerTerms.join(' + '))} = ${escapeXML(sumTxt)}` +
      `</text>`
    );
  } else {
    parts.push(
      `<text x="${padX}" y="${footY}" font-size="11.5" fill="${theme.dimText}">Each rank-1 matrix L_p is formed by multiplying column p of A by row p of B.</text>`
    );
  }

  parts.push(`</svg>`);
  return parts.join('\n');
}

/* ========================================================================== *
 * 4C. Mode 3: 'geometry2d' — 2D Linear Transformation Plane                   *
 * ========================================================================== */

function renderGeometry2DSVG(A, B, C, opts) {
  const { n, theme, fmtOpts } = opts;
  // geoStage: 0 = standard basis I, 1 = intermediate B, 2 = composite A*B (default 2)
  const stage = typeof opts.geoStage === 'number' ? Math.max(0, Math.min(2, opts.geoStage)) : 2;
  const selCol = opts.selectedCol !== null && opts.selectedCol >= 0 && opts.selectedCol < n ? opts.selectedCol : 0;

  const totalW = 920;
  const totalH = 560;
  const padX = 26;
  const headerH = 48;

  const planeX = padX;
  const planeY = headerH + 14;
  const planeW = 500;
  const planeH = 472;

  const sideX = planeX + planeW + 24;
  const sideW = totalW - sideX - padX;

  // Gather all 2D points to compute true-aspect world bounds
  const pts = [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
    [A[0][0], A[1][0]],
    [A[0][1], A[1][1]],
    [A[0][0] + A[0][1], A[1][0] + A[1][1]]
  ];
  for (let j = 0; j < n; j++) {
    pts.push([B[0][j], B[1][j]]);
    pts.push([C[0][j], C[1][j]]);
  }
  if (n === 2) {
    pts.push([B[0][0] + B[0][1], B[1][0] + B[1][1]]);
    pts.push([C[0][0] + C[0][1], C[1][0] + C[1][1]]);
  }

  let maxCoord = 1.6;
  for (const [px, py] of pts) {
    if (Math.abs(px) > maxCoord) maxCoord = Math.abs(px);
    if (Math.abs(py) > maxCoord) maxCoord = Math.abs(py);
  }
  const worldRadius = Math.ceil(maxCoord * 1.22 * 2) / 2;
  const usablePx = Math.min(planeW, planeH) - 52;
  const scale = usablePx / (2 * worldRadius);
  const originX = planeX + planeW / 2;
  const originY = planeY + planeH / 2;

  const sx = (wx) => +(originX + wx * scale).toFixed(2);
  const sy = (wy) => +(originY - wy * scale).toFixed(2);

  // Pick clean tick spacing
  let tickStep = 1;
  if (worldRadius > 12) tickStep = 5;
  else if (worldRadius > 6) tickStep = 2;

  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" class="mmv-svg" data-mode="geometry2d" viewBox="0 0 ${totalW} ${totalH}" width="100%" role="img" aria-label="2D linear transformation plane for A (2x2) times B (2x${n})">`
  );
  parts.push(buildSVGDefs(theme));
  parts.push(buildSVGStyle(theme));
  parts.push(`<rect x="0" y="0" width="${totalW}" height="${totalH}" rx="12" fill="${theme.bg}"/>`);

  // Header
  const stageLabels = [
    'Stage 0: Input Space (Standard Basis î, ĵ)',
    'Stage 1: Intermediate Transformation B',
    'Stage 2: Composite Transformation C = A · B'
  ];
  parts.push(
    `<text x="${padX}" y="30" font-size="15" font-weight="700" fill="${theme.text}">2D Linear Transformation Plane — Input → B → Composite (A · B)</text>`
  );
  parts.push(
    `<text x="${totalW - padX}" y="30" text-anchor="end" font-size="12" font-weight="600" fill="${theme.accentC}">${escapeXML(stageLabels[stage])}</text>`
  );
  parts.push(`<line x1="${padX}" y1="42" x2="${totalW - padX}" y2="42" stroke="${theme.subtleBorder}"/>`);

  // Clip path for coordinate plane
  parts.push(
    `<clipPath id="mmv-plane-clip"><rect x="${planeX}" y="${planeY}" width="${planeW}" height="${planeH}" rx="10"/></clipPath>`
  );
  parts.push(
    `<rect x="${planeX}" y="${planeY}" width="${planeW}" height="${planeH}" rx="10" fill="${theme.panelBg}" stroke="${theme.border}" stroke-width="1.3"/>`
  );

  parts.push(`<g clip-path="url(#mmv-plane-clip)">`);

  // Standard Cartesian background grid
  const maxTick = Math.ceil(worldRadius / tickStep) * tickStep;
  for (let t = -maxTick; t <= maxTick; t += tickStep) {
    if (t === 0) continue;
    parts.push(
      `<line x1="${sx(t)}" y1="${planeY}" x2="${sx(t)}" y2="${planeY + planeH}" stroke="${theme.gridMajor}" stroke-width="1"/>` +
      `<line x1="${planeX}" y1="${sy(t)}" x2="${planeX + planeW}" y2="${sy(t)}" stroke="${theme.gridMajor}" stroke-width="1"/>`
    );
  }

  // Transformed Linear Grid Overlay (under active transformation matrix M_grid)
  const gridMat = stage === 0 ? [[1, 0], [0, 1]] : stage === 1 && n === 2 ? B : stage >= 2 && n === 2 ? C : A;
  const gridStroke = stage === 1 ? theme.accentB : theme.accentC;
  if (stage >= 1) {
    const gSpan = Math.min(8, Math.ceil(worldRadius));
    for (let g = -gSpan; g <= gSpan; g++) {
      // Line 1: g * col0 + t * col1 for t in [-gSpan, gSpan]
      const x1a = g * gridMat[0][0] - gSpan * gridMat[0][1];
      const y1a = g * gridMat[1][0] - gSpan * gridMat[1][1];
      const x1b = g * gridMat[0][0] + gSpan * gridMat[0][1];
      const y1b = g * gridMat[1][0] + gSpan * gridMat[1][1];
      // Line 2: t * col0 + g * col1
      const x2a = -gSpan * gridMat[0][0] + g * gridMat[0][1];
      const y2a = -gSpan * gridMat[1][0] + g * gridMat[1][1];
      const x2b = gSpan * gridMat[0][0] + g * gridMat[0][1];
      const y2b = gSpan * gridMat[1][0] + g * gridMat[1][1];
      parts.push(
        `<line x1="${sx(x1a)}" y1="${sy(y1a)}" x2="${sx(x1b)}" y2="${sy(y1b)}" stroke="${gridStroke}" stroke-width="1" opacity="0.18"/>` +
        `<line x1="${sx(x2a)}" y1="${sy(y2a)}" x2="${sx(x2b)}" y2="${sy(y2b)}" stroke="${gridStroke}" stroke-width="1" opacity="0.18"/>`
      );
    }
  }

  // Main X & Y Axes
  parts.push(
    `<line x1="${planeX + 8}" y1="${originY}" x2="${planeX + planeW - 8}" y2="${originY}" stroke="${theme.axis}" stroke-width="1.6" marker-end="url(#mmv-arrow-axis)"/>` +
    `<line x1="${originX}" y1="${planeY + planeH - 8}" x2="${originX}" y2="${planeY + 8}" stroke="${theme.axis}" stroke-width="1.6" marker-end="url(#mmv-arrow-axis)"/>`
  );
  for (let t = -maxTick; t <= maxTick; t += tickStep) {
    if (t === 0) continue;
    const tx = sx(t);
    const ty = sy(t);
    if (tx > planeX + 22 && tx < planeX + planeW - 22) {
      parts.push(
        `<line x1="${tx}" y1="${originY - 3}" x2="${tx}" y2="${originY + 3}" stroke="${theme.axis}"/>` +
        `<text x="${tx}" y="${originY + 15}" text-anchor="middle" class="mmv-mono" font-size="9.5" fill="${theme.dimText}">${t}</text>`
      );
    }
    if (ty > planeY + 20 && ty < planeY + planeH - 20) {
      parts.push(
        `<line x1="${originX - 3}" y1="${ty}" x2="${originX + 3}" y2="${ty}" stroke="${theme.axis}"/>` +
        `<text x="${originX - 8}" y="${ty + 3.5}" text-anchor="end" class="mmv-mono" font-size="9.5" fill="${theme.dimText}">${t}</text>`
      );
    }
  }
  parts.push(
    `<text x="${planeX + planeW - 18}" y="${originY - 8}" class="mmv-mono" font-size="11" font-weight="700" fill="${theme.mutedText}">x</text>` +
    `<text x="${originX + 10}" y="${planeY + 20}" class="mmv-mono" font-size="11" font-weight="700" fill="${theme.mutedText}">y</text>`
  );

  // Unit square & standard basis î, ĵ
  const unitPoly = `${sx(0)},${sy(0)} ${sx(1)},${sy(0)} ${sx(1)},${sy(1)} ${sx(0)},${sy(1)}`;
  parts.push(
    `<polygon points="${unitPoly}" fill="${theme.iHat}" fill-opacity="${stage === 0 ? '0.16' : '0.06'}" stroke="${theme.iHat}" stroke-width="1.2" stroke-dasharray="4 3"/>`
  );
  parts.push(
    `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(0)}" stroke="${theme.iHat}" stroke-width="${stage === 0 ? '2.8' : '1.8'}" opacity="${stage === 0 ? '1' : '0.65'}" marker-end="url(#mmv-arrow-ihat)"/>` +
    `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(0)}" y2="${sy(1)}" stroke="${theme.jHat}" stroke-width="${stage === 0 ? '2.8' : '1.8'}" opacity="${stage === 0 ? '1' : '0.65'}" marker-end="url(#mmv-arrow-jhat)"/>` +
    `<text x="${sx(1) + 5}" y="${sy(0) - 6}" font-size="11.5" font-weight="700" fill="${theme.iHat}">î</text>` +
    `<text x="${sx(0) - 12}" y="${sy(1) - 4}" font-size="11.5" font-weight="700" fill="${theme.jHat}">ĵ</text>`
  );

  // Stage 1: Intermediate B columns / parallelogram / polygon
  if (stage >= 1) {
    if (n === 2) {
      const bPoly = `${sx(0)},${sy(0)} ${sx(B[0][0])},${sy(B[1][0])} ${sx(B[0][0] + B[0][1])},${sy(B[1][0] + B[1][1])} ${sx(B[0][1])},${sy(B[1][1])}`;
      parts.push(
        `<polygon points="${bPoly}" fill="${theme.accentB}" fill-opacity="${stage === 1 ? '0.20' : '0.09'}" stroke="${theme.accentB}" stroke-width="1.4" stroke-dasharray="${stage === 1 ? 'none' : '5 3'}"/>`
      );
    } else if (n >= 3) {
      const bVerts = Array.from({ length: n }, (_, j) => `${sx(B[0][j])},${sy(B[1][j])}`).join(' ');
      parts.push(
        `<polygon points="${bVerts}" fill="${theme.accentB}" fill-opacity="${stage === 1 ? '0.18' : '0.08'}" stroke="${theme.accentB}" stroke-width="1.4" stroke-dasharray="4 3"/>`
      );
    }
    for (let j = 0; j < n; j++) {
      const bx = B[0][j];
      const by = B[1][j];
      const isSel = selCol === j;
      parts.push(
        `<g class="mmv-geo-vec" data-geo-col="${j}">` +
          `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(bx)}" y2="${sy(by)}" stroke="${theme.accentB}" stroke-width="${isSel ? '2.8' : '1.9'}" stroke-dasharray="${stage === 2 ? '5 3' : 'none'}" opacity="${stage === 2 ? '0.78' : '1'}" marker-end="url(#mmv-arrow-b)"/>` +
          `<text x="${sx(bx) + 6}" y="${sy(by) - 5}" class="mmv-mono" font-size="11" font-weight="700" fill="${theme.accentB}">b_${j + 1}</text>` +
        `</g>`
      );
    }
  }

  // Stage 2: Composite C = A * B columns / parallelogram / trajectory arcs
  if (stage >= 2) {
    // Also show A*î and A*ĵ subtly if n !== 2 so A's basis action is clear
    if (n !== 2) {
      const aPoly = `${sx(0)},${sy(0)} ${sx(A[0][0])},${sy(A[1][0])} ${sx(A[0][0] + A[0][1])},${sy(A[1][0] + A[1][1])} ${sx(A[0][1])},${sy(A[1][1])}`;
      parts.push(
        `<polygon points="${aPoly}" fill="${theme.accentA}" fill-opacity="0.09" stroke="${theme.accentA}" stroke-width="1.1" stroke-dasharray="3 3"/>`
      );
    }
    if (n === 2) {
      const cPoly = `${sx(0)},${sy(0)} ${sx(C[0][0])},${sy(C[1][0])} ${sx(C[0][0] + C[0][1])},${sy(C[1][0] + C[1][1])} ${sx(C[0][1])},${sy(C[1][1])}`;
      parts.push(
        `<polygon points="${cPoly}" fill="${theme.accentC}" fill-opacity="0.22" stroke="${theme.accentC}" stroke-width="1.8"/>`
      );
    } else if (n >= 3) {
      const cVerts = Array.from({ length: n }, (_, j) => `${sx(C[0][j])},${sy(C[1][j])}`).join(' ');
      parts.push(
        `<polygon points="${cVerts}" fill="${theme.accentC}" fill-opacity="0.20" stroke="${theme.accentC}" stroke-width="1.8"/>`
      );
    }

    for (let j = 0; j < n; j++) {
      const bx = B[0][j];
      const by = B[1][j];
      const cx = C[0][j];
      const cy = C[1][j];
      const isSel = selCol === j;

      // Trajectory arc from b_j -> c_j
      const dist = Math.hypot(cx - bx, cy - by);
      if (dist > 1e-6) {
        const midX = (sx(bx) + sx(cx)) / 2 - (sy(cy) - sy(by)) * 0.16;
        const midY = (sy(by) + sy(cy)) / 2 + (sx(cx) - sx(bx)) * 0.16;
        parts.push(
          `<path d="M ${sx(bx)} ${sy(by)} Q ${midX.toFixed(1)} ${midY.toFixed(1)} ${sx(cx)} ${sy(cy)}" fill="none" stroke="${theme.activeStep}" stroke-width="${isSel ? '2' : '1.2'}" stroke-dasharray="4 3" opacity="${isSel ? '0.95' : '0.5'}" marker-end="url(#mmv-arrow-active)"/>`
        );
      }

      const coordTag = `c_${j + 1}(${formatNumber(cx, fmtOpts)}, ${formatNumber(cy, fmtOpts)})`;
      parts.push(
        `<g class="mmv-geo-vec" data-geo-col="${j}">` +
          `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(cx)}" y2="${sy(cy)}" stroke="${theme.accentC}" stroke-width="${isSel ? '3.2' : '2.3'}" marker-end="url(#mmv-arrow-c)"/>` +
          `<circle cx="${sx(cx)}" cy="${sy(cy)}" r="${isSel ? '4.5' : '3'}" fill="${theme.accentC}"/>` +
          `<text x="${sx(cx) + 7}" y="${sy(cy) + 4}" class="mmv-mono" font-size="11" font-weight="700" fill="${theme.text}">${escapeXML(coordTag)}</text>` +
        `</g>`
      );
    }
  }

  parts.push(`</g>`); // end clip-path

  // Legend badge inside top-left of plane
  parts.push(
    `<rect x="${planeX + 10}" y="${planeY + 10}" width="208" height="62" rx="8" fill="${theme.bg}" fill-opacity="0.9" stroke="${theme.subtleBorder}"/>` +
    `<text x="${planeX + 20}" y="${planeY + 27}" font-size="10.5" font-weight="700" fill="${theme.iHat}">── î, ĵ : Standard basis</text>` +
    `<text x="${planeX + 20}" y="${planeY + 44}" font-size="10.5" font-weight="700" fill="${theme.accentB}">- - b_j : Intermediate cols of B</text>` +
    `<text x="${planeX + 20}" y="${planeY + 61}" font-size="10.5" font-weight="700" fill="${theme.accentC}">── c_j = A·b_j : Composite cols of C</text>`
  );

  // Right Side Panel: Synchronized Matrices A, B, C + Determinants
  const renderCompactMatrix = (M, mName, title, accent, yTop, highlightCol) => {
    const rows = M.length;
    const cols = M[0].length;
    const cw = Math.min(62, Math.max(40, Math.floor((sideW - 36) / Math.max(cols, 2))));
    const ch = 30;
    const cg = 4;
    const bp = 6;
    const mw = cols * cw + (cols - 1) * cg + 2 * bp;
    const mh = rows * ch + (rows - 1) * cg + 2 * bp;
    const mx = sideX + 10;
    const my = yTop + 20;

    parts.push(`<text x="${mx}" y="${yTop + 12}" font-size="12" font-weight="700" fill="${accent}">${escapeXML(title)}</text>`);
    parts.push(renderMatrixBracketPath(mx, my, mw, mh, accent, 2));
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cx = mx + bp + c * (cw + cg);
        const cy = my + bp + r * (ch + cg);
        const isColHi = highlightCol === c;
        const fill = isColHi ? (mName === 'B' ? theme.accentBFill : mName === 'C' ? theme.accentCFill : theme.accentAFill) : theme.cellBg;
        const stroke = isColHi ? accent : theme.cellBorder;
        const txt = escapeXML(formatNumber(M[r][c], fmtOpts));
        parts.push(
          `<g class="mmv-cell-group" data-cell-matrix="${mName}" data-row="${r}" data-col="${c}">` +
            `<rect class="mmv-cell-box" x="${cx}" y="${cy}" width="${cw}" height="${ch}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="${isColHi ? '2.1' : '1'}"/>` +
            `<text x="${cx + cw / 2}" y="${cy + ch / 2 + 4}" text-anchor="middle" class="mmv-mono" font-size="11.5" font-weight="${isColHi ? '700' : '500'}" fill="${theme.text}">${txt}</text>` +
          `</g>`
        );
      }
    }
    return my + mh + 16;
  };

  let curY = planeY + 4;
  curY = renderCompactMatrix(A, 'A', 'Transformation A (2×2)', theme.accentA, curY, -1);
  curY = renderCompactMatrix(B, 'B', `Input / Intermediate B (2×${n})`, theme.accentB, curY, selCol);
  curY = renderCompactMatrix(C, 'C', `Composite C = A · B (2×${n})`, theme.accentC, curY, selCol);

  // Geometric invariants card
  const detA = det2x2(A);
  const orientTxt =
    Math.abs(detA) < 1e-10
      ? 'Singular (collapses area to lower dimension)'
      : detA < 0
      ? 'Reverses 2D orientation'
      : 'Preserves 2D orientation';

  const cardH = totalH - curY - 18;
  if (cardH >= 64) {
    parts.push(
      `<rect x="${sideX}" y="${curY}" width="${sideW}" height="${cardH}" rx="10" fill="${theme.panelBg}" stroke="${theme.border}"/>`
    );
    parts.push(
      `<text x="${sideX + 12}" y="${curY + 22}" font-size="11.5" font-weight="700" fill="${theme.text}">Geometric Properties</text>` +
      `<text x="${sideX + 12}" y="${curY + 42}" class="mmv-mono" font-size="11.5" fill="${theme.accentA}">det(A) = ${escapeXML(formatNumber(detA, fmtOpts))}</text>` +
      `<text x="${sideX + 12}" y="${curY + 59}" font-size="11" fill="${theme.mutedText}">${escapeXML(orientTxt)}</text>`
    );
    if (n === 2 && cardH >= 96) {
      const detB = det2x2(B);
      const detC = det2x2(C);
      parts.push(
        `<text x="${sideX + 12}" y="${curY + 78}" class="mmv-mono" font-size="11" fill="${theme.mutedText}">det(B) = ${escapeXML(formatNumber(detB, fmtOpts))},  det(A·B) = ${escapeXML(formatNumber(detC, fmtOpts))}</text>`
      );
    }
    if (cardH >= 118) {
      const bVec = `[${formatNumber(B[0][selCol], fmtOpts)}, ${formatNumber(B[1][selCol], fmtOpts)}]ᵀ`;
      const cVec = `[${formatNumber(C[0][selCol], fmtOpts)}, ${formatNumber(C[1][selCol], fmtOpts)}]ᵀ`;
      parts.push(
        `<text x="${sideX + 12}" y="${curY + 100}" class="mmv-mono" font-size="11" font-weight="600" fill="${theme.accentC}">b_${selCol + 1} ${escapeXML(bVec)} → c_${selCol + 1} ${escapeXML(cVec)}</text>`
      );
    }
  }

  parts.push(`</svg>`);
  return parts.join('\n');
}

/* ========================================================================== *
 * 5. Headless SVG Entrypoint: renderMatrixMulSVG(A, B, options)               *
 * ========================================================================== */

/**
 * Pure headless SVG renderer for 2D matrix multiplication C = A * B.
 * Works identically in Node.js (zero DOM required) and in the browser.
 *
 * @param {number[][]} A - Left matrix of shape m × k
 * @param {number[][]} B - Right matrix of shape k × n
 * @param {object} [options] - Rendering configuration
 * @returns {string} Standalone SVG markup
 */
function renderMatrixMulSVG(A, B, options = {}) {
  const { m, k, n } = validateMatrices(A, B);
  const mode = options.mode || 'falk';
  if (!VALID_MODES.includes(mode)) {
    throw new Error(`Invalid mode "${mode}". Expected one of: ${VALID_MODES.join(', ')}.`);
  }
  if (mode === 'geometry2d' && !(m === 2 && k === 2)) {
    throw new Error(
      `Mode "geometry2d" requires matrix A to be 2×2 (and B to be 2×n), but received A of shape ${m}×${k}.`
    );
  }

  const theme = THEMES[options.theme === 'dark' ? 'dark' : 'light'];
  const shading = options.shading !== false;
  const fmtOpts = {
    numberFormat: options.numberFormat || 'auto',
    precision: options.precision,
    formatter: options.formatter,
    maxDenominator: options.maxDenominator
  };

  let selectedRow = options.selectedRow !== undefined ? options.selectedRow : (options.row !== undefined ? options.row : 0);
  let selectedCol = options.selectedCol !== undefined ? options.selectedCol : (options.col !== undefined ? options.col : 0);
  let stepIndex = options.stepIndex !== undefined ? options.stepIndex : (options.p !== undefined ? options.p : null);

  if (selectedRow !== null && (selectedRow < 0 || selectedRow >= m)) {
    throw new RangeError(`selectedRow (${selectedRow}) out of bounds for A with ${m} row(s).`);
  }
  if (selectedCol !== null && (selectedCol < 0 || selectedCol >= n)) {
    throw new RangeError(`selectedCol (${selectedCol}) out of bounds for B with ${n} column(s).`);
  }
  if (stepIndex !== null && (stepIndex < 0 || stepIndex >= k)) {
    throw new RangeError(`stepIndex (${stepIndex}) out of bounds for inner dimension k = ${k}.`);
  }

  const C = multiplyMatrices(A, B);
  const renderOpts = {
    m,
    k,
    n,
    theme,
    shading,
    fmtOpts,
    selectedRow,
    selectedCol,
    stepIndex,
    geoStage: options.geoStage !== undefined ? options.geoStage : 2
  };

  if (mode === 'falk') {
    return renderFalkSVG(A, B, C, renderOpts);
  }
  if (mode === 'outer') {
    const layers = computeOuterProducts(A, B);
    return renderOuterSVG(A, B, C, layers, renderOpts);
  }
  return renderGeometry2DSVG(A, B, C, renderOpts);
}

/* ========================================================================== *
 * 6. Interactive Controller: class MatrixMulViz & createMatrixMulViz          *
 * ========================================================================== */

const WIDGET_CSS = `
.mmv-root {
  font-family: system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  color: #0f172a;
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 14px;
  padding: 14px;
  box-sizing: border-box;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}
.mmv-root[data-theme="dark"] {
  color: #f8fafc;
  background: #0f172a;
  border-color: #334155;
}
.mmv-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding-bottom: 12px;
  margin-bottom: 12px;
  border-bottom: 1px solid #e2e8f0;
}
.mmv-root[data-theme="dark"] .mmv-toolbar {
  border-bottom-color: #334155;
}
.mmv-btn-group {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}
.mmv-btn {
  appearance: none;
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  color: #1e293b;
  font-size: 12.5px;
  font-weight: 600;
  padding: 6px 11px;
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease;
  line-height: 1.2;
}
.mmv-btn:hover:not(:disabled) {
  background: #e2e8f0;
  border-color: #94a3b8;
}
.mmv-btn:disabled {
  opacity: 0.42;
  cursor: not-allowed;
}
.mmv-btn-active {
  background: #4f46e5 !important;
  border-color: #4338ca !important;
  color: #ffffff !important;
}
.mmv-root[data-theme="dark"] .mmv-btn {
  background: #1e293b;
  border-color: #475569;
  color: #e2e8f0;
}
.mmv-select {
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  color: #1e293b;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 8px;
  border-radius: 8px;
  cursor: pointer;
}
.mmv-root[data-theme="dark"] .mmv-select {
  background: #1e293b;
  border-color: #475569;
  color: #e2e8f0;
}
.mmv-canvas {
  width: 100%;
  overflow-x: auto;
}
.mmv-editor-drawer {
  margin-top: 12px;
  padding: 12px;
  border-radius: 10px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  display: none;
}
.mmv-editor-drawer.mmv-open {
  display: block;
}
.mmv-root[data-theme="dark"] .mmv-editor-drawer {
  background: #1e293b;
  border-color: #334155;
}
.mmv-editor-grids {
  display: flex;
  flex-wrap: wrap;
  gap: 20px;
  align-items: flex-start;
}
.mmv-editor-block h4 {
  margin: 0 0 8px 0;
  font-size: 12.5px;
  color: #475569;
}
.mmv-root[data-theme="dark"] .mmv-editor-block h4 {
  color: #cbd5e1;
}
.mmv-editor-table {
  display: grid;
  gap: 5px;
}
.mmv-cell-input {
  width: 58px;
  padding: 5px 6px;
  text-align: center;
  font-family: ui-monospace, 'SFMono-Regular', Menlo, Consolas, monospace;
  font-size: 12.5px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  background: #ffffff;
  color: #0f172a;
}
.mmv-cell-input:focus {
  outline: 2px solid #4f46e5;
  border-color: #4f46e5;
}
.mmv-status {
  margin-top: 8px;
  font-size: 12px;
  color: #64748b;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
`;

function injectWidgetStyles(doc) {
  if (!doc || typeof doc.createElement !== 'function') return;
  if (typeof doc.getElementById === 'function' && doc.getElementById('mmv-widget-styles')) return;
  const styleEl = doc.createElement('style');
  styleEl.id = 'mmv-widget-styles';
  styleEl.textContent = WIDGET_CSS;
  const target = doc.head || doc.documentElement || doc.body;
  if (target && typeof target.appendChild === 'function') {
    target.appendChild(styleEl);
  }
}

class MatrixMulViz {
  /**
   * @param {HTMLElement|string} container - Target DOM element or selector
   * @param {object} [options] - Configuration options
   */
  constructor(container, options = {}) {
    this._doc = options.document || (container && container.ownerDocument) || (typeof document !== 'undefined' ? document : null);
    if (typeof container === 'string') {
      if (!this._doc || typeof this._doc.querySelector !== 'function') {
        throw new Error(`Cannot resolve container selector "${container}" without a document.`);
      }
      this.container = this._doc.querySelector(container);
    } else {
      this.container = container;
    }

    if (!this.container || typeof this.container.appendChild !== 'function') {
      throw new TypeError('MatrixMulViz requires a valid DOM container element.');
    }

    const defaultA = options.A || [
      [2, -1, 0],
      [1, 3, -2]
    ];
    const defaultB = options.B || [
      [3, 1],
      [2, -1],
      [-1, 4]
    ];

    const { m, k, n } = validateMatrices(defaultA, defaultB);
    this._A = cloneMatrix(defaultA);
    this._B = cloneMatrix(defaultB);
    this._C = multiplyMatrices(this._A, this._B);
    this._m = m;
    this._k = k;
    this._n = n;

    const initialMode = options.mode || 'falk';
    if (!VALID_MODES.includes(initialMode)) {
      throw new Error(`Invalid mode "${initialMode}". Expected one of: ${VALID_MODES.join(', ')}.`);
    }
    if (initialMode === 'geometry2d' && !this.canUseGeometry2D()) {
      throw new Error(
        `Mode "geometry2d" requires matrix A to be 2×2 (and B to be 2×n), but received A of shape ${m}×${k}.`
      );
    }

    this._mode = initialMode;
    this._controls = options.controls !== false;
    this._editable = options.editable !== false;
    this._shading = options.shading !== false;
    this._theme = options.theme === 'dark' ? 'dark' : 'light';
    this._numberFormat = options.numberFormat || 'auto';
    this._precision = options.precision;
    this._formatter = options.formatter;
    this._speed = typeof options.speed === 'number' && options.speed > 0 ? options.speed : 1;
    this._baseIntervalMs = typeof options.intervalMs === 'number' && options.intervalMs >= 30 ? options.intervalMs : 850;
    this._loop = options.loop !== false;
    this._onChange = typeof options.onChange === 'function' ? options.onChange : null;

    this._selectedRow = options.selectedRow !== undefined ? options.selectedRow : 0;
    this._selectedCol = options.selectedCol !== undefined ? options.selectedCol : 0;
    this._stepIndex = options.stepIndex !== undefined ? options.stepIndex : null;
    this._geoStage = options.geoStage !== undefined ? options.geoStage : 2;

    this._isPlaying = false;
    this._timer = null;
    this._pinned = false;
    this._hoverHighlight = options.hoverHighlight !== false;
    this._editorOpen = Boolean(options.editorOpen);
    this._destroyed = false;

    this._boundClick = this._handleClick.bind(this);
    this._boundDblClick = this._handleDblClick.bind(this);
    this._boundMouseOver = this._handleMouseOver.bind(this);
    this._boundChange = this._handleChange.bind(this);

    this._mount();
    this._render();
  }

  canUseGeometry2D() {
    return this._m === 2 && this._k === 2;
  }

  getState() {
    return {
      mode: this._mode,
      m: this._m,
      k: this._k,
      n: this._n,
      A: cloneMatrix(this._A),
      B: cloneMatrix(this._B),
      C: cloneMatrix(this._C),
      selectedRow: this._selectedRow,
      selectedCol: this._selectedCol,
      stepIndex: this._stepIndex,
      geoStage: this._geoStage,
      isPlaying: this._isPlaying,
      speed: this._speed,
      shading: this._shading,
      numberFormat: this._numberFormat,
      theme: this._theme,
      canUseGeometry2D: this.canUseGeometry2D()
    };
  }

  setMatrices(A, B) {
    this._ensureAlive();
    const { m, k, n } = validateMatrices(A, B);
    this._A = cloneMatrix(A);
    this._B = cloneMatrix(B);
    this._C = multiplyMatrices(this._A, this._B);
    this._m = m;
    this._k = k;
    this._n = n;

    // Auto-fallback from geometry2d if new A is not 2x2
    if (this._mode === 'geometry2d' && !this.canUseGeometry2D()) {
      this._mode = 'falk';
    }

    this._selectedRow = 0;
    this._selectedCol = 0;
    this._stepIndex = null;
    this._geoStage = 2;

    this._rebuildEditorInputs();
    this._render();
    return this;
  }

  setMode(mode) {
    this._ensureAlive();
    if (!VALID_MODES.includes(mode)) {
      throw new Error(`Invalid mode "${mode}". Expected one of: ${VALID_MODES.join(', ')}.`);
    }
    if (mode === 'geometry2d' && !this.canUseGeometry2D()) {
      throw new Error(
        `Mode "geometry2d" requires matrix A to be 2×2 (and B to be 2×n), but current A has shape ${this._m}×${this._k}.`
      );
    }
    if (this._mode !== mode) {
      this._mode = mode;
      if (mode === 'outer') {
        this._stepIndex = null;
      } else if (mode === 'geometry2d') {
        this._geoStage = 2;
        if (this._selectedCol === null || this._selectedCol >= this._n) {
          this._selectedCol = 0;
        }
      }
      this._render();
    }
    return this;
  }

  highlightCell(i, j, p = null) {
    this._ensureAlive();
    if (i === null || j === null) {
      this._selectedRow = null;
      this._selectedCol = null;
      this._stepIndex = null;
      this._render();
      return this;
    }
    if (!Number.isInteger(i) || i < 0 || i >= this._m) {
      throw new RangeError(`Row index i (${i}) out of range [0, ${this._m - 1}].`);
    }
    if (!Number.isInteger(j) || j < 0 || j >= this._n) {
      throw new RangeError(`Column index j (${j}) out of range [0, ${this._n - 1}].`);
    }
    if (p !== null && (!Number.isInteger(p) || p < 0 || p >= this._k)) {
      throw new RangeError(`Step index p (${p}) out of range [0, ${this._k - 1}].`);
    }
    this._selectedRow = i;
    this._selectedCol = j;
    this._stepIndex = p;
    this._render();
    return this;
  }

  step(direction = 1) {
    this._ensureAlive();
    const dir = direction < 0 ? -1 : 1;

    if (this._mode === 'falk') {
      const total = this._m * this._n * this._k;
      let row = this._selectedRow !== null ? this._selectedRow : 0;
      let col = this._selectedCol !== null ? this._selectedCol : 0;

      if (this._stepIndex === null) {
        if (dir > 0) {
          this._selectedRow = row;
          this._selectedCol = col;
          this._stepIndex = 0;
        } else {
          this._selectedRow = this._m - 1;
          this._selectedCol = this._n - 1;
          this._stepIndex = this._k - 1;
        }
      } else {
        const flat = (row * this._n + col) * this._k + this._stepIndex;
        const nextFlat = flat + dir;
        if (nextFlat >= total) {
          if (this._isPlaying && !this._loop) {
            this._stepIndex = null;
            this.pause();
            return this;
          }
          this._selectedRow = 0;
          this._selectedCol = 0;
          this._stepIndex = 0;
        } else if (nextFlat < 0) {
          const wrapped = total - 1;
          const cellIdx = Math.floor(wrapped / this._k);
          this._selectedRow = Math.floor(cellIdx / this._n);
          this._selectedCol = cellIdx % this._n;
          this._stepIndex = wrapped % this._k;
        } else {
          const cellIdx = Math.floor(nextFlat / this._k);
          this._selectedRow = Math.floor(cellIdx / this._n);
          this._selectedCol = cellIdx % this._n;
          this._stepIndex = nextFlat % this._k;
        }
      }
    } else if (this._mode === 'outer') {
      // Cycles: 0 -> 1 -> ... -> k-1 -> null (final sum) -> 0
      if (this._stepIndex === null) {
        this._stepIndex = dir > 0 ? 0 : this._k - 1;
      } else {
        const next = this._stepIndex + dir;
        if (next >= this._k) {
          this._stepIndex = null;
          if (this._isPlaying && !this._loop) {
            this.pause();
            return this;
          }
        } else if (next < 0) {
          this._stepIndex = null;
        } else {
          this._stepIndex = next;
        }
      }
    } else if (this._mode === 'geometry2d') {
      // Cycles stages 0 -> 1 -> 2
      const nextStage = this._geoStage + dir;
      if (nextStage > 2) {
        if (this._isPlaying && !this._loop) {
          this._geoStage = 2;
          this.pause();
          return this;
        }
        this._geoStage = 0;
      } else if (nextStage < 0) {
        this._geoStage = 2;
      } else {
        this._geoStage = nextStage;
      }
    }

    this._render();
    return this;
  }

  stepBack() {
    return this.step(-1);
  }

  play() {
    this._ensureAlive();
    if (this._isPlaying) return this;
    this._isPlaying = true;
    this._scheduleNextTick();
    this._syncToolbarState();
    this._notify();
    return this;
  }

  pause() {
    this._ensureAlive();
    if (this._timer !== null) {
      clearInterval(this._timer);
      this._timer = null;
    }
    this._isPlaying = false;
    this._syncToolbarState();
    this._render();
    return this;
  }

  reset() {
    this._ensureAlive();
    if (this._timer !== null) {
      clearInterval(this._timer);
      this._timer = null;
    }
    this._isPlaying = false;
    this._pinned = false;
    this._selectedRow = 0;
    this._selectedCol = 0;
    this._stepIndex = null;
    this._geoStage = 2;
    this._render();
    return this;
  }

  setSpeed(speed) {
    this._ensureAlive();
    if (typeof speed !== 'number' || !Number.isFinite(speed) || speed <= 0) {
      throw new RangeError('Speed must be a positive finite number.');
    }
    this._speed = speed;
    if (this._isPlaying) {
      this._scheduleNextTick();
    }
    this._syncToolbarState();
    return this;
  }

  setShading(enabled) {
    this._ensureAlive();
    this._shading = Boolean(enabled);
    this._render();
    return this;
  }

  setNumberFormat(format) {
    this._ensureAlive();
    this._numberFormat = format;
    this._render();
    return this;
  }

  setTheme(theme) {
    this._ensureAlive();
    this._theme = theme === 'dark' ? 'dark' : 'light';
    if (this._root) {
      this._root.setAttribute('data-theme', this._theme);
    }
    this._render();
    return this;
  }

  exportSVG() {
    this._ensureAlive();
    return renderMatrixMulSVG(this._A, this._B, {
      mode: this._mode,
      theme: this._theme,
      shading: this._shading,
      numberFormat: this._numberFormat,
      precision: this._precision,
      formatter: this._formatter,
      selectedRow: this._selectedRow,
      selectedCol: this._selectedCol,
      stepIndex: this._stepIndex,
      geoStage: this._geoStage
    });
  }

  destroy() {
    if (this._destroyed) return;
    if (this._timer !== null) {
      clearInterval(this._timer);
      this._timer = null;
    }
    this._isPlaying = false;
    if (this._root) {
      if (typeof this._root.removeEventListener === 'function') {
        this._root.removeEventListener('click', this._boundClick);
        this._root.removeEventListener('dblclick', this._boundDblClick);
        this._root.removeEventListener('mouseover', this._boundMouseOver);
        this._root.removeEventListener('change', this._boundChange);
      }
      if (this._root.parentNode && typeof this._root.parentNode.removeChild === 'function') {
        this._root.parentNode.removeChild(this._root);
      } else if (typeof this.container.removeChild === 'function') {
        try {
          this.container.removeChild(this._root);
        } catch {
          // ignore if already detached
        }
      }
    }
    this._root = null;
    this._canvas = null;
    this._toolbar = null;
    this._editorDrawer = null;
    this._destroyed = true;
  }

  /* ---- Private Implementation ---- */

  _ensureAlive() {
    if (this._destroyed) {
      throw new Error('MatrixMulViz instance has been destroyed.');
    }
  }

  _scheduleNextTick() {
    if (this._timer !== null) {
      clearInterval(this._timer);
    }
    const ms = Math.max(40, Math.round(this._baseIntervalMs / this._speed));
    this._timer = setInterval(() => {
      if (this._destroyed || !this._isPlaying) return;
      this.step(1);
    }, ms);
  }

  _mount() {
    const doc = this._doc;
    injectWidgetStyles(doc);

    this.container.innerHTML = '';
    const root = doc.createElement('div');
    root.className = 'mmv-root';
    root.setAttribute('data-theme', this._theme);
    this._root = root;

    if (this._controls) {
      const toolbar = doc.createElement('div');
      toolbar.className = 'mmv-toolbar';
      toolbar.innerHTML =
        `<div class="mmv-btn-group" role="group" aria-label="Visualization mode">` +
          `<button type="button" class="mmv-btn" data-action="mode" data-mode-val="falk">Falk Grid</button>` +
          `<button type="button" class="mmv-btn" data-action="mode" data-mode-val="outer">Outer Product</button>` +
          `<button type="button" class="mmv-btn" data-action="mode" data-mode-val="geometry2d">2D Geometry</button>` +
        `</div>` +
        `<div class="mmv-btn-group" role="group" aria-label="Playback controls">` +
          `<button type="button" class="mmv-btn" data-action="step-back" title="Previous step">◀ Step</button>` +
          `<button type="button" class="mmv-btn" data-action="play-pause" title="Play or pause stepping">▶ Play</button>` +
          `<button type="button" class="mmv-btn" data-action="step-fwd" title="Next step">Step ▶</button>` +
          `<button type="button" class="mmv-btn" data-action="reset" title="Reset view">↺ Reset</button>` +
          `<select class="mmv-select" data-action="speed" aria-label="Playback speed">` +
            `<option value="0.5">0.5×</option>` +
            `<option value="1" selected>1×</option>` +
            `<option value="2">2×</option>` +
            `<option value="4">4×</option>` +
          `</select>` +
        `</div>` +
        `<div class="mmv-btn-group" role="group" aria-label="Display options">` +
          `<button type="button" class="mmv-btn" data-action="toggle-shading" title="Toggle sign/magnitude cell shading">Shading</button>` +
          `<select class="mmv-select" data-action="format" aria-label="Number format">` +
            `<option value="auto">Auto</option>` +
            `<option value="fraction">Fraction</option>` +
            `<option value="fixed">Fixed (2dp)</option>` +
          `</select>` +
          (this._editable ? `<button type="button" class="mmv-btn" data-action="toggle-editor">✎ Edit A, B</button>` : '') +
        `</div>`;
      this._toolbar = toolbar;
      root.appendChild(toolbar);
    }

    const canvas = doc.createElement('div');
    canvas.className = 'mmv-canvas';
    this._canvas = canvas;
    root.appendChild(canvas);

    if (this._controls && this._editable) {
      const drawer = doc.createElement('div');
      drawer.className = 'mmv-editor-drawer' + (this._editorOpen ? ' mmv-open' : '');
      this._editorDrawer = drawer;
      root.appendChild(drawer);
      this._rebuildEditorInputs();
    }

    const status = doc.createElement('div');
    status.className = 'mmv-status';
    this._statusEl = status;
    root.appendChild(status);

    if (typeof root.addEventListener === 'function') {
      root.addEventListener('click', this._boundClick);
      root.addEventListener('dblclick', this._boundDblClick);
      root.addEventListener('mouseover', this._boundMouseOver);
      root.addEventListener('change', this._boundChange);
    }

    this.container.appendChild(root);
  }

  _rebuildEditorInputs() {
    if (!this._editorDrawer) return;
    const fmt = { numberFormat: this._numberFormat };
    const buildGrid = (M, name) => {
      const rows = M.length;
      const cols = M[0].length;
      const inputs = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = escapeXML(formatNumber(M[r][c], fmt));
          inputs.push(
            `<input type="text" class="mmv-cell-input" data-edit-matrix="${name}" data-row="${r}" data-col="${c}" value="${val}" aria-label="${name}[${r + 1},${c + 1}]"/>`
          );
        }
      }
      return (
        `<div class="mmv-editor-block">` +
          `<h4>Matrix ${name} (${rows}×${cols}) — numbers or fractions like 1/2</h4>` +
          `<div class="mmv-editor-table" style="grid-template-columns: repeat(${cols}, auto);">${inputs.join('')}</div>` +
        `</div>`
      );
    };
    this._editorDrawer.innerHTML = `<div class="mmv-editor-grids">${buildGrid(this._A, 'A')}${buildGrid(this._B, 'B')}</div>`;
  }

  _syncToolbarState() {
    if (!this._toolbar || typeof this._toolbar.querySelectorAll !== 'function') return;
    const geoOk = this.canUseGeometry2D();

    const buttons = this._toolbar.querySelectorAll('button[data-action]');
    for (const btn of buttons) {
      const action = btn.getAttribute('data-action');
      if (action === 'mode') {
        const mv = btn.getAttribute('data-mode-val');
        const isCurrent = mv === this._mode;
        btn.className = isCurrent ? 'mmv-btn mmv-btn-active' : 'mmv-btn';
        if (mv === 'geometry2d') {
          btn.disabled = !geoOk;
          btn.title = geoOk
            ? '2D Linear Transformation Plane'
            : 'Requires Matrix A to be 2×2 (and B to be 2×n)';
        }
      } else if (action === 'play-pause') {
        btn.textContent = this._isPlaying ? '⏸ Pause' : '▶ Play';
        btn.className = this._isPlaying ? 'mmv-btn mmv-btn-active' : 'mmv-btn';
      } else if (action === 'toggle-shading') {
        btn.className = this._shading ? 'mmv-btn mmv-btn-active' : 'mmv-btn';
      } else if (action === 'toggle-editor') {
        btn.className = this._editorOpen ? 'mmv-btn mmv-btn-active' : 'mmv-btn';
      }
    }

    const selects = this._toolbar.querySelectorAll('select[data-action]');
    for (const sel of selects) {
      const action = sel.getAttribute('data-action');
      if (action === 'speed') sel.value = String(this._speed);
      if (action === 'format') sel.value = this._numberFormat;
    }
  }

  _render() {
    if (this._destroyed || !this._canvas) return;
    this._canvas.innerHTML = this.exportSVG();
    this._syncToolbarState();

    if (this._statusEl) {
      const shapeSummary = `A (${this._m}×${this._k}) · B (${this._k}×${this._n}) = C (${this._m}×${this._n})`;
      let detail = '';
      if (this._mode === 'falk' && this._selectedRow !== null && this._selectedCol !== null) {
        detail =
          this._stepIndex !== null
            ? `Cell C[${this._selectedRow + 1},${this._selectedCol + 1}] — Step ${this._stepIndex + 1} of ${this._k}`
            : `Cell C[${this._selectedRow + 1},${this._selectedCol + 1}] selected`;
      } else if (this._mode === 'outer') {
        detail =
          this._stepIndex !== null
            ? `Layer L_${this._stepIndex + 1} of ${this._k}`
            : `All ${this._k} rank-1 outer product layer(s)`;
      } else if (this._mode === 'geometry2d') {
        detail = `2D Stage ${this._geoStage}/2 — Highlighted column b_${(this._selectedCol || 0) + 1}`;
      }
      this._statusEl.innerHTML = `<span>${escapeXML(shapeSummary)}</span><span>${escapeXML(detail)}</span>`;
    }

    this._notify();
  }

  _notify() {
    if (this._onChange) {
      this._onChange(this.getState());
    }
  }

  _findClosestAttr(target, attrName) {
    let el = target;
    while (el && el !== this._root) {
      if (typeof el.getAttribute === 'function') {
        const val = el.getAttribute(attrName);
        if (val !== null && val !== undefined) return el;
      }
      el = el.parentNode;
    }
    return null;
  }

  _handleClick(event) {
    if (this._destroyed || !event || !event.target) return;

    // 1. Toolbar action buttons
    const actionBtn = this._findClosestAttr(event.target, 'data-action');
    if (actionBtn && actionBtn.tagName && actionBtn.tagName.toUpperCase() === 'BUTTON') {
      const action = actionBtn.getAttribute('data-action');
      if (action === 'mode') {
        const nextMode = actionBtn.getAttribute('data-mode-val');
        if (nextMode === 'geometry2d' && !this.canUseGeometry2D()) return;
        this.setMode(nextMode);
      } else if (action === 'play-pause') {
        if (this._isPlaying) this.pause();
        else this.play();
      } else if (action === 'step-fwd') {
        this.pause();
        this.step(1);
      } else if (action === 'step-back') {
        this.pause();
        this.step(-1);
      } else if (action === 'reset') {
        this.reset();
      } else if (action === 'toggle-shading') {
        this.setShading(!this._shading);
      } else if (action === 'toggle-editor' && this._editorDrawer) {
        this._editorOpen = !this._editorOpen;
        this._editorDrawer.className = 'mmv-editor-drawer' + (this._editorOpen ? ' mmv-open' : '');
        this._syncToolbarState();
      }
      return;
    }

    // 2. Geometry2D vector click
    const geoVec = this._findClosestAttr(event.target, 'data-geo-col');
    if (geoVec) {
      const col = Number(geoVec.getAttribute('data-geo-col'));
      if (Number.isInteger(col) && col >= 0 && col < this._n) {
        this._selectedCol = col;
        this._render();
      }
      return;
    }

    // 3. Matrix cell click inside SVG
    const cellGroup = this._findClosestAttr(event.target, 'data-cell-matrix');
    if (cellGroup) {
      const matName = cellGroup.getAttribute('data-cell-matrix');
      const r = Number(cellGroup.getAttribute('data-row'));
      const c = Number(cellGroup.getAttribute('data-col'));
      if (matName === 'C') {
        this._pinned = true;
        this.highlightCell(r, c, null);
      } else if (matName === 'A') {
        this._pinned = true;
        if (this._mode === 'falk') {
          const col = this._selectedCol !== null ? this._selectedCol : 0;
          this.highlightCell(r, col, c);
        } else if (this._mode === 'outer') {
          this._stepIndex = c;
          this._render();
        }
      } else if (matName === 'B') {
        this._pinned = true;
        if (this._mode === 'falk') {
          const row = this._selectedRow !== null ? this._selectedRow : 0;
          this.highlightCell(row, c, r);
        } else if (this._mode === 'outer') {
          this._stepIndex = r;
          this._render();
        } else if (this._mode === 'geometry2d') {
          this._selectedCol = c;
          this._render();
        }
      }
      return;
    }

    // 4. Outer-product layer card click
    const layerCard = this._findClosestAttr(event.target, 'data-outer-layer');
    if (layerCard) {
      const p = Number(layerCard.getAttribute('data-outer-layer'));
      if (Number.isInteger(p) && p >= 0 && p < this._k) {
        this._stepIndex = this._stepIndex === p ? null : p;
        this._render();
      }
    }
  }

  _handleMouseOver(event) {
    if (this._destroyed || !this._hoverHighlight || this._pinned || this._isPlaying || this._stepIndex !== null) return;
    if (!event || !event.target) return;

    const cellGroup = this._findClosestAttr(event.target, 'data-cell-matrix');
    if (cellGroup && cellGroup.getAttribute('data-cell-matrix') === 'C') {
      const r = Number(cellGroup.getAttribute('data-row'));
      const c = Number(cellGroup.getAttribute('data-col'));
      if (Number.isInteger(r) && Number.isInteger(c) && (r !== this._selectedRow || c !== this._selectedCol)) {
        this._selectedRow = r;
        this._selectedCol = c;
        this._render();
      }
      return;
    }

    if (this._mode === 'geometry2d') {
      const geoVec = this._findClosestAttr(event.target, 'data-geo-col');
      if (geoVec) {
        const col = Number(geoVec.getAttribute('data-geo-col'));
        if (Number.isInteger(col) && col >= 0 && col < this._n && col !== this._selectedCol) {
          this._selectedCol = col;
          this._render();
        }
      }
    }
  }

  _handleDblClick(event) {
    if (this._destroyed || !this._editable || !this._editorDrawer || !event || !event.target) return;
    const cellGroup = this._findClosestAttr(event.target, 'data-cell-matrix');
    if (!cellGroup) return;
    const matName = cellGroup.getAttribute('data-cell-matrix');
    if (matName !== 'A' && matName !== 'B') return;

    this._editorOpen = true;
    this._editorDrawer.className = 'mmv-editor-drawer mmv-open';
    this._syncToolbarState();

    const r = cellGroup.getAttribute('data-row');
    const c = cellGroup.getAttribute('data-col');
    if (typeof this._editorDrawer.querySelector === 'function') {
      const input = this._editorDrawer.querySelector(
        `input[data-edit-matrix="${matName}"][data-row="${r}"][data-col="${c}"]`
      );
      if (input && typeof input.focus === 'function') {
        input.focus();
        if (typeof input.select === 'function') input.select();
      }
    }
  }

  _handleChange(event) {
    if (this._destroyed || !event || !event.target) return;
    const target = event.target;

    if (typeof target.getAttribute === 'function') {
      const action = target.getAttribute('data-action');
      if (action === 'speed') {
        const sp = Number(target.value);
        if (Number.isFinite(sp) && sp > 0) this.setSpeed(sp);
        return;
      }
      if (action === 'format') {
        this.setNumberFormat(target.value);
        this._rebuildEditorInputs();
        return;
      }

      const editMat = target.getAttribute('data-edit-matrix');
      if (editMat === 'A' || editMat === 'B') {
        const r = Number(target.getAttribute('data-row'));
        const c = Number(target.getAttribute('data-col'));
        const parsed = parseNumericInput(target.value);
        const targetM = editMat === 'A' ? this._A : this._B;
        if (!Number.isFinite(parsed)) {
          target.value = formatNumber(targetM[r][c], { numberFormat: this._numberFormat });
          return;
        }
        targetM[r][c] = parsed;
        this._C = multiplyMatrices(this._A, this._B);
        this._render();
      }
    }
  }
}

/**
 * Factory helper to mount an interactive MatrixMulViz instance.
 */
function createMatrixMulViz(container, options = {}) {
  return new MatrixMulViz(container, options);
}

// Attach static utilities onto MatrixMulViz for convenient single-symbol consumption
MatrixMulViz.MatrixMulViz = MatrixMulViz;
MatrixMulViz.createMatrixMulViz = createMatrixMulViz;
MatrixMulViz.renderMatrixMulSVG = renderMatrixMulSVG;
MatrixMulViz.multiplyMatrices = multiplyMatrices;
MatrixMulViz.validateMatrices = validateMatrices;
MatrixMulViz.computeOuterProducts = computeOuterProducts;
MatrixMulViz.isGeometry2DSupported = isGeometry2DSupported;
MatrixMulViz.formatNumber = formatNumber;
MatrixMulViz.parseNumericInput = parseNumericInput;
MatrixMulViz.PRESETS = PRESETS;

  return MatrixMulViz;
});
