import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const CM = require(path.join(rootDir, 'src/companion-math.js'));
const VizLib = require(path.join(rootDir, 'lib/matrix-mul-viz.js'));

test('Steps 1–4: 6-Snapshot Triangle produces exact integer covariances and zero cross-error', () => {
  const sc = CM.buildScenario('triangle6');
  assert.equal(sc.N, 6);
  assert.deepEqual(sc.Sigma_s, [
    [6, 0],
    [0, 2]
  ]);

  const hatAlice = CM.recoverTarget(sc, 0, 1, 2);
  assert.deepEqual(hatAlice.leftHalf, [
    [1, -2],
    [1, 0]
  ]);
  assert.deepEqual(hatAlice.P_hat, [
    [8, 4],
    [4, 8]
  ]);
  assert.deepEqual(hatAlice.Psi_hat, [
    [3, 3],
    [3, 3]
  ]);
  assert.deepEqual(hatAlice.P_hat, hatAlice.trueP);
  assert.deepEqual(hatAlice.Psi_hat, hatAlice.truePsi);
});

test('Step 4: 4x4 Two-Observer Seesaw leaves all 16 entries of the 4x4 covariance matrix invariant', () => {
  const sc = CM.buildScenario('triangle6');
  const base = CM.twoObserverSeesaw(sc, 1.0);
  const shifted = CM.twoObserverSeesaw(sc, 1.25);

  assert.notDeepEqual(base.P1_new, shifted.P1_new);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      assert.ok(Math.abs(base.matrix4x4[r][c] - shifted.matrix4x4[r][c]) < 1e-10);
    }
  }
});

test('Step 5: Real-world & Exact-12 pipelines get progressively closer to "reality" (Raw > Glasses > Solo > Fused)', () => {
  for (const kind of ['drone', 'weather', 'phones', 'exact12']) {
    const res = CM.runStep5Pipeline({
      kind,
      N: 80,
      seed: 7,
      activeMask: [true, true, true],
      useLandmarkAnchor: true
    });

    const obs0 = res.perObserver[0];
    assert.ok(
      obs0.rmsGlasses < obs0.rmsRaw,
      `${kind}: Glasses RMS (${obs0.rmsGlasses}) should beat Raw (${obs0.rmsRaw})`
    );
    assert.ok(
      obs0.rmsSolo < obs0.rmsGlasses,
      `${kind}: Solo denoised RMS (${obs0.rmsSolo}) should beat Glasses (${obs0.rmsGlasses})`
    );
    assert.ok(
      res.rmsFused < obs0.rmsSolo,
      `${kind}: 3-sensor Fused RMS (${res.rmsFused}) should beat Solo denoised (${obs0.rmsSolo})`
    );

    // Hua dominance check: fused error covariance determinant is strictly smaller than every solo sensor's
    const detFused = CM.det2x2(res.fusedErrCov);
    res.perObserver.forEach((po) => {
      assert.ok(detFused < CM.det2x2(po.soloErrCov));
      assert.ok(detFused < CM.det2x2(po.glassesErrCov));
    });

    // Ellipse boundary generator produces 48 valid finite 2D coordinates
    const ell = CM.covarianceEllipsePoints(res.fusedErrCov, [0, 0], 48);
    assert.equal(ell.length, 48);
  }
});

test('Step 5: Unanchored mode recovers shared Bob-frame "reality" s_tilde = A_2 * S', () => {
  const res = CM.runStep5Pipeline({
    kind: 'exact12',
    activeMask: [true, true, true],
    useLandmarkAnchor: false
  });
  const expectedBobReality = CM.mulMat(res.observers[1].A, res.S);
  assert.deepEqual(res.targetReality, expectedBobReality);
  assert.ok(res.rmsFused < res.perObserver[0].rmsGlasses);
});

test('Offline HTML & JS assets exist with zero external CDN links and valid JS syntax', () => {
  const html = fs.readFileSync(path.join(rootDir, 'index.html'), 'utf8');
  assert.ok(!/https?:\/\//i.test(html), 'index.html should contain zero external URLs');
  const appCode = fs.readFileSync(path.join(rootDir, 'app.js'), 'utf8');
  new vm.Script(appCode, { filename: 'app.js' });

  const svg = VizLib.renderMatrixMulSVG([[1, -2], [1, 0]], [[4, 8], [-2, 2]], {
    mode: 'falk',
    numberFormat: 'fraction'
  });
  assert.ok(svg.startsWith('<svg') && svg.includes('</svg>'));
});
