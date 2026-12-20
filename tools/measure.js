// Animation accuracy metrics for site/index.html, run in the page by tools/measure_replay.py.
// Steps the replay without drawing through windows of game time and reports:
//   skate_*            ft/s that a planted toe slides along the floor (0 = perfect)
//   clip_switch_*      how often a player's clip changes (lower = steadier)
//   ball_pops_per_min  frames where the drawn ball moves > 0.4 ft differently from the data ball
//   ball_jerks_per_min frames where the drawn ball's velocity changes abruptly (second difference
//                      > 0.4 ft) while the data ball's does not (< 0.25 ft): artificial jumps
//   ball_dev_mean      how far (ft) the drawn ball is from the tracked ball
//   held_gap_*         ft between the held ball's surface and the nearest hand
//   release_dist_mean  ft from the shooter's fingers to the tracked ball at the release frame
window.MEASURE = (segments, secs) => {
  const RP = REPLAY, dt = 1 / 30, byClip = {}, pairs = {}, out = {skate: [], switches: 0, playerSec: 0, pops: 0, jerks: 0, steps: 0, dev: [], gap: [], release: []};
  const cache = {};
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
      const h = RP.H[Math.floor(RP.t)];
      if (h >= 0 && RP.pm[h].visible && dp.y > 2.5) {
        let m = 1e9;
        for (const n of ['hand_L', 'hand_R', 'fingers_L', 'fingers_R']) { bone(h, n).getWorldPosition(v); m = Math.min(m, v.distanceTo(bp)); }
        out.gap.push(Math.max(0, m - 0.39 - 0.25));
      }
      for (const s of RP.meta.shots) if (s.shooter != null && s.f > tPrev && s.f <= RP.t && RP.pm[s.shooter].visible) {
        let m = 1e9;
        for (const n of ['fingers_L', 'fingers_R']) { bone(s.shooter, n).getWorldPosition(v); m = Math.min(m, v.distanceTo(dp)); }
        out.release.push(m);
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
    held_gap_mean: mean(out.gap), held_gap_p90: q(out.gap, 0.9), release_dist_mean: mean(out.release), release_n: out.release.length};
};
