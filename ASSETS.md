# 3D court and player assets

Arena and basketball player for the replay, aimed at the look of a TV broadcast, built in
Blender 4.5 from Python scripts. The scripts are the source; the `.blend` and `.glb` files are their output and can be
rebuilt at any time. The replay page (`site/index.html`) uses them; see "In the replay" below.

## Files

```
site/assets/court.glb      arena: maple floor with NBA markings in gold, royal-blue keys and apron
                           (home wordmarks, centre emblem), hoops + nets, red bench chairs,
                           courtside fans, scorer's table, LED boards around the floor and between
                           the decks, two-tier stands with a home crowd, jumbotron (221k tris, 10.8 MB)
site/assets/player.glb     one rigged player, 30 bones, 17 baked clips          (67k tris, 3.1 MB)
site/assets/player.json    clip metadata: duration, loop, native speed, direction, release/catch time
site/player-kit.js         loader + Player class (team colours, numbers, clip blending, locomotion)
site/preview.html          asset check page: every clip, moving players, single clip
blender/court.blend        Blender scene of the court   (output of build_court.py)
blender/player.blend       Blender scene of the player  (output of build_player.py)
blender/*.py               the build scripts (see "Rebuild")
tools/test_assets.py       headless three.js r128 check + screenshots/assets-*.png
```

## Coordinates

- Units are **feet**, the same as the tracking data.
- Court GLB: centre court at the origin, long axis along three.js **x** (−47…47), width along
  **z** (−25…25), floor at y = 0. Tracking data maps as `three.x = x − 47`, `three.z = y − 25`.
- Rims: centre at (±41.75, 9.968, 0), radius 0.78 (regulation 10 ft rim height, 18 in rim).
- Player: feet on y = 0, faces **+Z** at `rotation.y = 0`, rest height 6.6 ft. To face a heading
  `(vx, vz)`, set `rotation.y = atan2(vx, vz)`.
- Clips are **in place** (no root motion). Moving the player across the floor is the page's job;
  locomotion clips are played at `timeScale = groundSpeed / clip.speed` so the feet do not slide.

## The ball

The rig has a non-deforming bone named `ball`. Its world position is the ball centre while the
player holds it; its scale is 1 while held and 0 once released. `Player.ballInHand(v3)` returns
true and fills `v3` while the scale is above 0.5. The page owns the free ball (flight, bounce) and
should switch to the bone position while `ballInHand` is true. Ball radius is 0.39 ft (`meta.ballRadius`).

`release` (shots, pass) and `catch` (rebound) in player.json are the times, in seconds into the
clip, where the ball leaves or reaches the hands. `ball_free` clips (dribble, dribble_run) move the
`ball` bone through the whole bounce, so the page can just follow it.

## Clips

| clip | length (s) | loop | native speed (ft/s) | notes |
|---|---|---|---|---|
| idle | 2.0 | yes | | relaxed stance, breathing |
| defense | 1.0 | yes | | low stance, arms out |
| hold | 1.5 | yes | | triple threat, ball at right hip |
| walk | 1.1 | yes | 2.5 | stroll, 109 steps/min |
| walk_fast | 1.0 | yes | 4.6 | brisk walk, 120 steps/min |
| jog | 0.767 | yes | 7.5 | 157 steps/min |
| run | 0.7 | yes | 12.5 | 171 steps/min |
| sprint | 0.633 | yes | 18 | 189 steps/min |
| backpedal | 0.5 | yes | 6 | moves toward −Z |
| slide_left / slide_right | 0.433 | yes | 5 | defensive shuffle toward +X / −X |
| dribble | 0.6 | yes | | standing dribble, ball follows the bone |
| dribble_run | 0.767 | yes | 7.5 | dribble while jogging |
| jumpshot | 1.767 | no | | release at 0.74 s |
| freethrow | 2.033 | no | | release at 0.97 s |
| layup | 1.733 | no | | release at 0.90 s |
| pass | 0.933 | no | | chest pass, release at 0.32 s |
| rebound | 1.4 | no | | jump, catch in front of the face at 0.70 s |
| celebrate | 0.8 | yes | | fist pump |

Each locomotion clip starts its cycle with the left foot coming down, and `player.json` gives its
`duty` (share of the cycle a foot is on the floor) besides its speed.

`Player.locomote(vx, vz, dt)` picks idle (under 0.9 ft/s) or the walking / running gait whose own
speed is nearest, sets the playback rate and turns the player smoothly toward the heading. (The
replay blends neighbouring gaits instead; see below.)

## Using it (three.js r128)

```html
<script src=".../three@0.128.0/build/three.min.js"></script>
<script src=".../three@0.128.0/examples/js/loaders/GLTFLoader.js"></script>
<script src=".../three@0.128.0/examples/js/utils/SkeletonUtils.js"></script>
<script src="player-kit.js"></script>
<script>
const kit = await PlayerKit.load('assets/');       // {court, template, clips, meta, ball}
scene.add(kit.court, kit.ball);
const p = new PlayerKit.Player(kit, {team: PlayerKit.TEAMS.GSW, number: '30', name: 'Curry', seed: 3});
scene.add(p.root);
// each frame:
p.root.position.set(x - 47, 0, y - 25);
p.locomote(vx, vz, dt);         // or p.play('jumpshot', {restart: true})
p.update(dt);
if (p.ballInHand(v)) kit.ball.position.copy(v);
</script>
```

Materials in the player GLB are named `Skin, Eye, Iris, Brows, Hair, HairTall, Beard, Jersey,
Trim, Shorts, Socks, Shoes, Sole, Laces`; `Player` clones and recolours them per team and per
player. With `seed`, skin and hair tones vary, the hair is a close crop, a fuller cut or shaved
(`Hair` / `HairTall` hidden), and about half the players wear a beard; `hairStyle` and `beard`
options override that. The jersey front/back is a canvas texture drawn at runtime (team word,
number, name, a faint knit).

## Quality checks

`blender/anim_preview.py` measures every clip in Blender on the deformed mesh:

- lowest point of the mesh above the floor: ≥ 0.000 ft in every clip (no sinking into the floor)
- distance between hands and ball while held: 0.000 ft in every clip
- foot slide while planted, at native speed (worst frame): walk 0.13, walk_fast 0.18, jog 0.27,
  run 0.52, sprint 0.69, backpedal 0.35, slides 0.25 / 0.43 ft/s
- minimum gap between the feet: ≥ 0.60 ft (feet never cross through each other)

`tools/test_assets.py` loads both GLBs in three.js r128 (the replay's version) and checks that all
19 clips load with the durations in player.json and that the console has no errors. It writes
screenshots to `screenshots/assets-*.png`.

## Rebuild

Needs Blender 4.5 (`blender` on PATH) and Python 3 with numpy, scikit-image and Pillow.

```bash
python3 blender/make_body_mesh.py build/body_tv.npz        # SDF sculpt -> high-res meshes (~2 min)
blender -b --factory-startup -P blender/build_player.py   # rig, skin, animate, export player
python3 blender/make_textures.py court build/court_tex     # court floor + arena textures
blender -b --factory-startup -P blender/build_court.py    # build + export the arena
python3 tools/test_assets.py                               # three.js check + screenshots
```

`tools/test_assets.py` serves `site/` locally and loads three.js r128 from `vendor/package`
(ignored by git). To set that up once: `mkdir -p vendor && cd vendor && npm pack three@0.128.0 && tar xzf three-0.128.0.tgz`.
It needs Python Playwright and a Chromium (set `CHROME=/path/to/chrome` if it is not at
`/opt/pw-browsers/chromium`).

Useful options: `build_player.py -- --preview DIR` renders contact sheets of every clip;
`CHECKS_ONLY=1 ... --preview DIR` only writes `DIR/anim_checks.json`;
`build_court.py -- --preview DIR` renders broadcast, baseline, hoop and wide views.

How the player is made: the body and each garment are signed distance fields
(`sdf_body.py`: an athlete of 6.6 ft with real proportions, muscles, a face with eyes, brows and
lips, a tank jersey, baggy shorts, socks and high-top shoes) meshed with marching cubes
(sampled coarse to fine, in parallel) and decimated, so clothing is separate geometry. Skin under the jersey and shorts is removed (it can never be seen and would
poke through). Weights come from Blender's automatic weights, with the trunk replaced by a smooth
spine profile and the shorts' waist tied to the pelvis so crouches and knee lifts do not fold
the cloth. Animation is generated in `anim_clips.py`: two-bone IK for arms and legs, a gait
generator whose foot speed matches the ground at plant and lift, a floor-contact solver, and hand
targets locked to the ball while it is held. Walking and running come from `stride()`: cadence,
stance time and stride length follow gait-lab figures for a tall athlete (the stride, not the
cadence, does most of the speeding up); the planted foot moves back at exactly the ground speed;
the swing leg is driven by thigh and knee angles keyed over the swing (heel kick behind, knee
drive, the shank swinging out and the foot pawing back into the next contact), leaving and
meeting the floor at the ground speed; the hips sink wherever a planted foot would be out of
reach; arms pump from the shoulder with the elbow near 90 degrees, more flexed in front.

## In the replay

`site/index.html` loads the arena and players next to the tracking data. If the GLBs cannot
load, it keeps the drawn court and cylinder markers. What each player does comes from the data:

- **Movement.** Positions are smoothed over ±2.5 frames. Ground speed and direction relative to
  where the player looks pick running forward, a defensive slide or a backpedal; a new mode has
  to hold for 0.2 s. Running forward blends the two gaits either side of the speed (walk 2.5,
  walk_fast 4.6, jog 7.5, run 12.5, sprint 18 ft/s) by it, and the stride phase turns at speed
  over the blended stride length, so stride length and cadence both change with speed and the
  feet keep pace; slides and backpedals play at `speed / clip speed` within a rate range. Each
  moving state keeps its own phase; a new one starts at the same point of the left foot's cycle
  as the one it replaces, or from standing with the left foot flat under the body. A change that
  turns the body round (backpedal to run, slide to run) waits, at most 0.4 s, for a foot to be
  flat under the hips and pivots over it. The body turns so each clip's own travel direction
  (forward, sideways, backwards) is the real one, with a turn-rate cap. Ball handlers look at the basket they attack,
  everyone else at the ball; defenders slide and backpedal up to 8 ft/s, others run.
- **Feet.** Standing players stay put until the tracked position drifts 0.5 ft, then take a
  shuffle step. A toe the clip plants is pinned where it landed and the leg bends (two-bone IK)
  to keep it there; past 0.75 ft (1.1 ft during a pivot) it is dragged rather than snapped free.
- **Standing.** The ball handler dribbles, in phase with the bounces in the data, or holds;
  defenders within 30 ft of the basket they defend take the defensive stance; others idle.
- **Events**, found once when the game loads:
  - shots from `meta.json` play jumpshot, layup (under 5 ft) or freethrow (clock stopped,
    12–17 ft). `meta.json`'s frame is where the ball first rises past 6.5 ft, still in the hands;
    the clip is timed to the real release, a few frames later, where the ball starts pulling
    away from the shooter. The rig lets go at 8.4 ft and real releases run from 8 to 10 ft, so
    the shooter jumps up to 1.0 ft higher than the clip (layups 1.3) and both arms reach (IK) to
    carry the ball toward the tracked release point, as far as they can while keeping their grip;
  - the nearest opponent within 7 ft of a shooter, if not running, contests: the rebound clip's
    jump peaks just after the release, facing the shooter;
  - a rebound is the first player to reach the ball after a shot, taking it above 6 ft;
  - a pass is possession moving to a teammate within 1.8 s with the ball staying below 12 ft.
  Event clips are driven by game time, so scrubbing and speed changes stay in sync. A pass while
  running plays on the upper body only, over the running legs. In rebound and contest jumps the
  tracked drift is taken up in the air.
- **Ball.** Drawn from the data, the holder's hands, beside the dribbling hand at the tracked
  height, or the shooter's hands. A change of source must hold for 0.1 s (shot and pass releases
  go at once) and is inertialized: position and velocity carry over and the difference dies out
  as a critically damped spring. It spins: backspin in flight (about 2 turns/s on shots), rolling
  on the floor.
- **Nets** stretch, recoil and sway when the ball drops through a rim in the data (110 times).
- **Floor.** Varnished maple (a clear coat reflecting the arena lights) with royal-blue keys and
  apron, gold lines and a generic centre emblem in the home colours; the team words are text, no
  team or league logos are reproduced.
- **Arena.** The shot clocks and the four scoreboard screens show the frame's game and shot
  clock. The floor mirrors the players, stanchions and tables (not the crowd or overlays) with a
  Fresnel weight; skipped on small or low-core devices. The stands are a painted home crowd
  (heads and shoulders above the seat backs, mostly blue and gold), dimmed and slightly
  desaturated so the lit court stands out; courtside fans are modelled, seated, with real
  proportions.
- **Broadcast camera** pans with the play from the sideline like a TV main camera (a spring
  toward the ball, pulled toward the players' centre), framing about 64 ft of court; it cuts
  rather than pans after a scrub. The roof, scoreboard and lights hide in the overhead view.

`window.REPLAY` exposes the frame time, events and per-player state for testing, and
`tools/measure_replay.py` (with `tools/measure.js`) steps the replay headlessly and reports
animation metrics: planted-foot slide, clip changes, ball jerks and deviation from the data, the
gap between a held ball and the hand, and the hand-to-ball distance at every shot's release.
Results append to `screenshots/metrics.jsonl`.

## Notes

- Draw calls: the courtside fans and chairs are one mesh each, coloured through a small palette
  texture (`to_palette` in build_court.py), and do not cast shadows; a player's eyes, brows and
  laces are on layer 1, so the shadow and floor-reflection passes skip them. A frame of the
  broadcast view is about 440 draw calls and 2.2M triangles over all passes (shadow, reflection,
  main, bloom).

- File size: the court GLB is 9.7 MB, mostly the 4096×2048 floor texture and the stands. GitHub
  Pages serves it fine; for a host with a lower limit the
  floor can go to 2048×1024 and Draco compression can be added.
- The artifact host refused `.bin` files before (see HANDOFF.md). If it also refuses `.glb`,
  the GLBs can be embedded as base64 text, the same way `frames.gz.txt` is.
- Blender MCP was not available in the session that built these, so Blender was driven
  directly from these scripts (same `bpy` API). The scripts run unchanged in Blender's Text
  Editor or through Blender MCP's code execution.
