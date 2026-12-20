// Animation accuracy metrics for site/index.html, run in the page by tools/measure_replay.py.
// Steps the replay without drawing through windows of game time and reports:
//   skate_*            ft/s that a planted toe slides along the floor (0 = perfect)
//   clip_switch_*      how often a player's clip changes (lower = steadier)
//   ball_pops_per_min  frames where the drawn ball moves > 0.4 ft differently from the data ball
//   ball_jerks_per_min frames where the drawn ball's velocity changes abruptly (second difference
//                      > 0.4 ft) while the data ball's does not (< 0.25 ft): artificial jumps
//   ball_dev_mean      how far (ft) the drawn ball is from the tracked ball
//   held_gap_*         ft between the held ball's surface and the nearest hand (_steady: only
//                      where the tracked handler is the same player 4 frames either side)
//   release_dist_mean  ft from the shooter's fingers to the tracked ball at meta's shot frame
//                      (where the ball first rises past 6.5 ft, usually still in the hands)
//   release_true_mean  the same at the real release: the frame where the ball starts to pull
//                      away from the shooter
window.MEASURE = (segments, secs) => {
  const RP = REPLAY, dt = 1 / 30, byClip = {}, pairs = {}, out = {skate: [], switches: 0, playerSec: 0, pops: 0, jerks: 0, steps: 0, dev: [], gap: [], release: []};
  const cache = {};
  // the real release, found the same way as the page does (if the page has not done it already)
  const D = RP.data, NN = RP.N;
  const slot = (i, r) => { for (let k = 0; k < 10; k++) if (D.pid[i*10+k] === r) return k; return -1; };
  const relOf = s => {
    if (s.rel != null) return s.rel;
    let dmin = 1e9;
    for (let i = s.f; i < Math.min(NN, s.f + 15); i++) {
      const k = slot(i, s.shooter); if (k < 0 || D.qA[i] !== D.qA[s.f]) break;
      const d = Math.hypot(D.ball[i*3]/100 - D.pxy[(i*10+k)*2]/100, D.ball[i*3+1]/100 - D.pxy[(i*10+k)*2+1]/100);
      if (i > s.f && d > dmin + 0.45) return i - 0.5;
      dmin = Math.min(dmin, d);
    }
    return Math.min(NN - 1, s.f + 4);
  };
  const shots = RP.meta.shots.filter(s => s.shooter != null).map(s => ({...s, rel: relOf(s)}));
  out.relTrue = []; out.relBall = [];
  const bone = (r, n) => (cache[r + n] ||= RP.ST[r].pl.root.getObjectByName(n));
  const v = new THREE.Vector3();
  for (const t0 of segments) {
    RP.t = t0; RP.step(0);
    const prevToe = {}, prevClip = {};
    const prevBall = RP.ball.position.clone(), prevData = RP.dataBall.clone();
    let dB = null, dD = null;
    const tEnd = t0 + secs * 25;
    while (RP.t < tEnd) {
      const tPrev = RP.t;
      RP.step(dt);
      out.steps++;
      for (let r = 0; r < RP.pm.length; r++) {
        const g = RP.pm[r];
        if (!g.visible || !RP.ST[r]) { delete prevToe[r + 'L']; delete prevToe[r + 'R']; delete prevClip[r]; continue; }
        g.updateMatrixWorld(true);
        out.playerSec += dt;
        const c = RP.ST[r].pl.currentName;
        if (prevClip[r] && prevClip[r] !== c) { out.switches++; const k = prevClip[r] + '>' + c; pairs[k] = (pairs[k] || 0) + 1; }
        prevClip[r] = c;
        for (const side of 'LR') {
          bone(r, 'toe_' + side).getWorldPosition(v);
          const pv = prevToe[r + side];
          if (pv && v.y < 0.16 && pv.y < 0.16) { const k = Math.hypot(v.x - pv.x, v.z - pv.z) / dt; out.skate.push(k); const b = (byClip[c + (RP.ST[r].oName ? '+' + RP.ST[r].oName : '')] ||= [0, 0]); b[0] += k; b[1]++; }
          prevToe[r + side] = v.clone();
        }
      }
      const bp = RP.ball.position, dp = RP.dataBall;
      const ex = Math.hypot(bp.x - prevBall.x - (dp.x - prevData.x), bp.y - prevBall.y - (dp.y - prevData.y), bp.z - prevBall.z - (dp.z - prevData.z));
      if (ex > 0.4) out.pops++;
      const nB = bp.clone().sub(prevBall), nD = dp.clone().sub(prevData);
      if (dB && nB.distanceTo(dB) > 0.4 && nD.distanceTo(dD) < 0.25) out.jerks++;
      dB = nB; dD = nD;
      out.dev.push(bp.distanceTo(dp));
      prevBall.copy(bp); prevData.copy(dp);
      const fi = Math.floor(RP.t), h = RP.H[fi];
      if (h >= 0 && RP.pm[h].visible && dp.y > 2.5) {
        let m = 1e9;
        for (const n of ['hand_L', 'hand_R', 'fingers_L', 'fingers_R']) { bone(h, n).getWorldPosition(v); m = Math.min(m, v.distanceTo(bp)); }
        out.gap.push(Math.max(0, m - 0.39 - 0.25));
        // the same where the tracked handler is steady (same player 4 frames either side)
        let steady = true; for (let k = fi - 4; k <= fi + 4; k++) if (RP.H[k] !== h) { steady = false; break; }
        if (steady) (out.gapS ||= []).push(Math.max(0, m - 0.39 - 0.25));
      }
      for (const s of RP.meta.shots) if (s.shooter != null && s.f > tPrev && s.f <= RP.t && RP.pm[s.shooter].visible) {
        let m = 1e9;
        for (const n of ['fingers_L', 'fingers_R']) { bone(s.shooter, n).getWorldPosition(v); m = Math.min(m, v.distanceTo(dp)); }
        out.release.push(m);
      }
      for (const s of shots) if (s.rel > tPrev && s.rel <= RP.t && RP.pm[s.shooter].visible) {
        let m = 1e9, mb = 1e9;
        for (const n of ['fingers_L', 'fingers_R']) { bone(s.shooter, n).getWorldPosition(v); m = Math.min(m, v.distanceTo(dp)); mb = Math.min(mb, v.distanceTo(bp)); }
        out.relTrue.push(m); out.relBall.push(mb);
      }
    }
  }
  const q = (a, p) => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y); return +b[Math.floor(p * (b.length - 1))].toFixed(3); };
  const mean = a => a.length ? +(a.reduce((x, y) => x + y, 0) / a.length).toFixed(3) : null;
  const top = Object.entries(pairs).sort((a, b) => b[1] - a[1]).slice(0, 12);
  const clipSk = Object.fromEntries(Object.entries(byClip).sort((a, b) => b[1][0] - a[1][0]).slice(0, 12).map(([k, v]) => [k, [+(v[0] / v[1]).toFixed(2), v[1]]]));
  return {detail: {switches: top, skate_by_clip: clipSk}, steps: out.steps, skate_mean: mean(out.skate), skate_p90: q(out.skate, 0.9), skate_samples: out.skate.length,
    clip_switch_per_player_min: +(out.switches / out.playerSec * 60).toFixed(2),
    ball_pops_per_min: +(out.pops / (out.steps * dt) * 60).toFixed(2), ball_jerks_per_min: +(out.jerks / (out.steps * dt) * 60).toFixed(2), ball_dev_mean: mean(out.dev),
    held_gap_mean: mean(out.gap), held_gap_p90: q(out.gap, 0.9), held_gap_steady: mean(out.gapS || []), release_dist_mean: mean(out.release), release_n: out.release.length,
    release_true_mean: mean(out.relTrue), release_true_ball_mean: mean(out.relBall), release_true_n: out.relTrue.length};
};

// Release accuracy over every detected shot: steps from 1.6 s before each real release to just
// after it and reports fingers-to-ball distances there (more shots than MEASURE's windows hold).
window.MEASURE_REL = () => {
  const RP = REPLAY, dt = 1 / 30, v = new THREE.Vector3(), all = [], allBall = [], byClip = {};
  const D = RP.data, NN = RP.N;
  const slot = (i, r) => { for (let k = 0; k < 10; k++) if (D.pid[i*10+k] === r) return k; return -1; };
  for (const s0 of RP.meta.shots) {
    if (s0.shooter == null) continue;
    let rel = s0.rel;
    if (rel == null) {
      let dmin = 1e9; rel = Math.min(NN - 1, s0.f + 4);
      for (let i = s0.f; i < Math.min(NN, s0.f + 15); i++) {
        const k = slot(i, s0.shooter); if (k < 0 || D.qA[i] !== D.qA[s0.f]) break;
        const d = Math.hypot(D.ball[i*3]/100 - D.pxy[(i*10+k)*2]/100, D.ball[i*3+1]/100 - D.pxy[(i*10+k)*2+1]/100);
        if (i > s0.f && d > dmin + 0.45) { rel = i - 0.5; break; }
        dmin = Math.min(dmin, d);
      }
    }
    RP.t = Math.max(0, rel - 40); RP.step(0);
    while (RP.t < rel) {
      const tPrev = RP.t; RP.step(dt);
      if (rel > tPrev && rel <= RP.t && RP.pm[s0.shooter].visible) {
        let m = 1e9, mb = 1e9;
        for (const n of ['fingers_L', 'fingers_R']) { RP.ST[s0.shooter].pl.root.getObjectByName(n).getWorldPosition(v); m = Math.min(m, v.distanceTo(RP.dataBall)); mb = Math.min(mb, v.distanceTo(RP.ball.position)); }
        all.push(m); allBall.push(mb);
        const c = RP.ST[s0.shooter].pl.currentName; (byClip[c] ||= []).push(+m.toFixed(2));
      }
    }
  }
  const mean = a => a.length ? +(a.reduce((x, y) => x + y, 0) / a.length).toFixed(3) : null;
  const med = a => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y); return +b[b.length >> 1].toFixed(3); };
  return {rel_all_mean: mean(all), rel_all_median: med(all), rel_all_ball_mean: mean(allBall), rel_all_n: all.length,
    rel_by_clip: Object.fromEntries(Object.entries(byClip).map(([k, a]) => [k, [mean(a), a.length]]))};
};
