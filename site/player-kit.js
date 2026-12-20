/* PlayerKit: loads the Blender-built arena and animated player (assets/*.glb) for three.js r128.
 *
 * Needs: three.min.js, examples/js/loaders/GLTFLoader.js, examples/js/utils/SkeletonUtils.js
 *
 *   const kit = await PlayerKit.load('assets/');
 *   scene.add(kit.court);                       // arena, court centered at the origin, feet, Y up
 *   const p = new PlayerKit.Player(kit, {team: PlayerKit.TEAMS.GSW, number: '30', name: 'CURRY'});
 *   scene.add(p.root);
 *   p.play('idle');                             // or p.locomote(vx, vz, dt) every frame
 *   p.update(dt);
 *   if (p.ballInHand(v3)) ball.position.copy(v3);
 *
 * Units are feet. Players face +Z at rotation.y = 0. Clip metadata (durations, loop flags,
 * native locomotion speeds, release times) comes from assets/player.json.
 */
(function () {
  const T = THREE;

  const TEAMS = {
    GSW: {jersey: '#1D428A', text: '#FFC72C', outline: '#ffffff', trim: '#FFC72C', shorts: '#1D428A', socks: '#ffffff', shoes: '#1D428A', word: 'WARRIORS'},
    CLE: {jersey: '#860038', text: '#FDBB30', outline: '#041E42', trim: '#FDBB30', shorts: '#860038', socks: '#ffffff', shoes: '#111111', word: 'CAVALIERS'},
    TOY: {jersey: '#FF7F32', text: '#3D8FE6', outline: '#ffffff', trim: '#3D8FE6', shorts: '#FF7F32', socks: '#FF7F32', shoes: '#49A8F2', word: ''}
  };
  const SKINS = ['#e3b08c', '#c98f68', '#a8714c', '#87563a', '#6a3f29', '#4e2d1c'];
  const HAIRS = ['#2a1d17', '#4a3226', '#151515', '#6b4a2b', '#1c1410'];

  function loadGLB(url) {
    return new Promise((res, rej) => new T.GLTFLoader().load(url, res, undefined, rej));
  }

  async function load(base = 'assets/') {
    const [court, player, meta] = await Promise.all([
      loadGLB(base + 'court.glb'), loadGLB(base + 'player.glb'),
      fetch(base + 'player.json').then(r => r.json())
    ]);
    const kit = {court: court.scene, template: player.scene, clips: {}, meta};
    player.animations.forEach(a => { kit.clips[a.name] = a; });
    kit.ball = kit.court.getObjectByName('Basketball');
    kit.court.traverse(o => {
      if (!o.isMesh) return;
      o.receiveShadow = true;
      if (/Stanchion|Rim|Net|Table|Backboard/.test(o.name)) o.castShadow = true;   // not the courtside crowd: off the lit floor, its shadows do not show
      const m = o.material;
      if (m && m.name === 'Glass') { m.depthWrite = false; o.renderOrder = 2; }
      if (m && m.map) m.map.anisotropy = 8;
    });
    kit.template.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    return kit;
  }

  // Jersey texture: left half front, right half back; v = 0 is the tucked hem (3.55 ft on the
  // model), v = 1 is above the shoulders (5.75 ft). Matches the UVs from blender/build_player.py.
  function jerseyTexture(team, number, name) {
    const S = 1024, c = document.createElement('canvas');
    c.width = c.height = S;
    const g = c.getContext('2d');
    g.fillStyle = team.jersey; g.fillRect(0, 0, S, S);
    // mesh fabric: a faint diagonal knit so the shirt does not read as plastic up close
    g.globalAlpha = 0.05; g.fillStyle = '#000';
    for (let y = 0; y < S; y += 4) for (let x = (y >> 2) % 2 * 2; x < S; x += 4) g.fillRect(x, y, 2, 2);
    g.globalAlpha = 1;
    const row = z => (1 - (z - 3.55) / 2.20) * S;      // body height (ft) -> canvas row
    g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round';
    const txt = (s, x, y, px, lw, sx = 1) => {
      g.save(); g.translate(x, y); g.scale(sx, 1);
      g.font = `900 ${px}px "Arial Black", "Arial", sans-serif`;
      g.lineWidth = lw; g.strokeStyle = team.outline; g.strokeText(s, 0, 0);
      g.fillStyle = team.text; g.fillText(s, 0, 0);
      g.restore();
    };
    const fit = (s, px, w) => { g.font = `900 ${px}px "Arial Black", "Arial", sans-serif`; return Math.min(1, w / g.measureText(s).width); };
    if (team.word) txt(team.word, S * 0.25, row(5.02), S * 0.05, 8, fit(team.word, S * 0.05, S * 0.36));
    txt(number, S * 0.25, row(4.62), S * 0.15, 14);
    const nm = (name || '').toUpperCase();
    txt(nm, S * 0.75, row(5.12), S * 0.045, 6, fit(nm, S * 0.045, S * 0.34));
    txt(number, S * 0.75, row(4.58), S * 0.20, 16);
    const t = new T.CanvasTexture(c);
    t.flipY = false; t.encoding = T.sRGBEncoding; t.anisotropy = 4;
    return t;
  }

  // Pick a locomotion clip and playback rate from ground speed (ft/s), so feet do not skate.
  const GAITS = ['walk', 'jog', 'sprint'];

  class Player {
    constructor(kit, opts = {}) {
      this.kit = kit;
      this.root = T.SkeletonUtils.clone(kit.template);
      const team = opts.team || TEAMS.TOY;
      const skin = opts.skin || SKINS[(opts.seed || 0) % SKINS.length];
      const seed = opts.seed || 0;
      const hair = opts.hair || HAIRS[seed % HAIRS.length];
      // hair: close crop, high-top or shaved; about half the players wear a beard
      const style = opts.hairStyle ?? ['crop', 'tall', 'crop', 'shaved', 'crop'][(seed >> 1) % 5];
      const beard = opts.beard ?? ((seed * 5 + 3) % 7 < 3);
      const cache = {};
      this.root.traverse(o => {
        if (!o.isMesh) return;
        o.frustumCulled = false;    // skinned bounds do not follow jumps
        // details too small to show in a shadow or a floor reflection: layer 1 is drawn by the
        // main camera only (shadow and reflection cameras see layer 0), saving two draws each
        if (/^(Eye|Iris|Brows|Laces)$/.test((Array.isArray(o.material) ? o.material[0] : o.material).name)) o.layers.set(1);
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        const out = mats.map(m => {
          if (cache[m.name]) return cache[m.name];
          const n = m.clone();
          const set = hex => n.color.set(hex).convertSRGBToLinear();   // glTF colors are linear
          switch (m.name) {
            case 'Jersey': n.map = jerseyTexture(team, opts.number || '00', opts.name || ''); n.color.set('#ffffff'); break;
            case 'Trim': set(team.trim); break;
            case 'Shorts': set(team.shorts); break;
            case 'Socks': set(team.socks); break;
            case 'Shoes': set(team.shoes); break;
            case 'Skin': set(skin); break;
            case 'Hair': set(hair); n.visible = style === 'crop'; break;
            case 'HairTall': set(hair); n.visible = style === 'tall'; break;
            case 'Beard': set(hair); n.visible = beard; break;
            case 'Brows': set(hair); n.color.multiplyScalar(0.7); break;
          }
          return (cache[m.name] = n);
        });
        o.material = Array.isArray(o.material) ? out : out[0];
      });
      const s = (opts.height || 6.6) / kit.meta.height;
      this.root.scale.setScalar(s);
      this.scale = s;
      this.mixer = new T.AnimationMixer(this.root);
      this.actions = {};
      for (const k in kit.clips) {
        const a = this.mixer.clipAction(kit.clips[k]);
        const info = kit.meta.clips[k] || {};
        if (!info.loop) { a.setLoop(T.LoopOnce); a.clampWhenFinished = true; }
        this.actions[k] = a;
      }
      this.ballBone = this.root.getObjectByName('ball');
      this.current = null;
      this.yaw = 0;
    }

    play(name, {fade = 0.2, timeScale = 1, restart = false} = {}) {
      const a = this.actions[name];
      if (!a) return;
      a.timeScale = timeScale;
      if (this.current === a && !restart) return;
      a.reset().setEffectiveWeight(1).play();
      if (this.current) this.current.crossFadeTo(a, fade, false);
      this.current = a;
      this.currentName = name;
    }

    // Choose idle or a walking / running gait from the ground velocity and face the travel direction.
    locomote(vx, vz, dt, {idle = 'idle', turnRate = 8} = {}) {
      const sp = Math.hypot(vx, vz) / this.scale;      // in the model's own feet
      if (sp > 0.6) {
        const want = Math.atan2(vx, vz);
        let d = want - this.yaw;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        this.yaw += d * Math.min(1, dt * turnRate);
        this.root.rotation.y = this.yaw;
      }
      if (sp < 0.9) { this.play(idle, {fade: 0.25}); return; }
      const C = this.kit.meta.clips;
      // the gait whose own speed is nearest (the replay blends neighbouring gaits instead)
      const g = ['walk', 'walk_fast', 'jog', 'run', 'sprint'].filter(k => C[k])
        .reduce((b, k) => Math.abs(Math.log(sp / C[k].speed)) < Math.abs(Math.log(sp / C[b].speed)) ? k : b);
      const rate = Math.max(0.6, Math.min(1.7, sp / C[g].speed));
      if (this.currentName !== g) this.play(g, {fade: 0.18, timeScale: rate});
      else this.current.timeScale = rate;
    }

    update(dt) { this.mixer.update(dt); }

    // World position of the ball while the current clip holds it; false when released.
    ballInHand(target) {
      const b = this.ballBone;
      if (!b) return false;
      this.root.updateMatrixWorld(true);
      if (b.scale.x < 0.5) return false;
      b.getWorldPosition(target);
      return true;
    }
  }

  window.PlayerKit = {load, Player, TEAMS, SKINS, HAIRS, jerseyTexture};
})();
