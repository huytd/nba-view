# NBA 3D tracking replay: handoff

## What this is

A browser 3D replay (three.js r128) of a full NBA game, **Cavaliers at Warriors, Dec 25, 2015**
(NBA game id `0021500438`). It is built from SportVU optical tracking data: all 10 players and the
ball at 25 Hz, 85,450 frames covering the whole game.

It came out of a question about building 3D visualizations from live NBA and NFL game-cast data.
What we found:

- **Public live feeds (ESPN's undocumented site API, NBA live data) carry events only.** For the
  NBA, that means play-by-play with shot x/y. For the NFL, it means ball spot, down, distance and
  yards. A live 3D view from these feeds can show shot arcs or drive progress, but not player
  movement.
- **Player tracking (NBA Hawk-Eye, NFL Next Gen Stats) is not public live.** It is only available
  historically: the 2015–16 SportVU dumps (used here) and the NFL Big Data Bowl datasets on Kaggle.
- So this prototype shows the player-movement side with historical data.

Live version (owner-only for now): https://claude.ai/artifact/W3WHyAiXGUpsGutyQrsNaf
(artifact slug `eb328f94-8c16-4be3-8b0c-458853638854`).

## Layout

```
site/                 everything the page serves (open site/index.html through a local server)
  index.html          the whole app: HTML + CSS + one inline script, no build step
  meta.json           roster, team names, detected shots, quarter start frames
  frames.gz.txt       frame data: base64( gzip( frames.bin ) )
  games/0022501117/   CLE at GSW, Apr 2 2026, rebuilt from the play-by-play (same two files);
                      opened with index.html?game=2026-04-02 or the picker under the player
tools/
  pack.py             raw SportVU JSON -> frames.bin + meta.json (dedupe, quantize, shot detection)
  encode.py           frames.bin -> frames.gz.txt
  test.py             headless Playwright run: loads the page, clicks around, saves 5 screenshots
  synth_game.py       play-by-play -> meta.json + frames.gz.txt for seasons without public tracking
  data/<gameId>-roster.json   jersey numbers, positions and first names for synth_game.py
data/
  12.25.2015.CLE.at.GSW.7z   raw source (113 MB JSON once extracted)
screenshots/          what the current build looks like (desktop, cameras, follow-player, 390px mobile)
```

## Rebuild the data

```bash
pip install py7zr numpy
python3 -c "import py7zr; py7zr.SevenZipFile('data/12.25.2015.CLE.at.GSW.7z').extractall('raw')"
python3 tools/pack.py raw/0021500438.json build      # writes build/frames.bin, build/meta.json
python3 tools/encode.py build/frames.bin site/frames.gz.txt
cp build/meta.json site/
```

Other games: every 2015–16 game through Jan 23, 2016 is in
https://github.com/linouk23/NBA-Player-Movements under `data/2016.NBA.Raw.SportVU.Game.Logs/`
(~6 MB each, 650 files). Clone with `--filter=blob:none --no-checkout`, then
`git checkout HEAD -- <one file>` to avoid pulling ~4 GB.

## Reconstructed games (2025-26)

No player tracking is public after 2015-16 (the league's Hawk-Eye data goes only to teams and
partners). `tools/synth_game.py` rebuilds a game from the play-by-play instead, in the same format:

```bash
curl -LO https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets/cdnnba_2025.tar.xz
tar xf cdnnba_2025.tar.xz            # cdnnba_2025.csv: every 2025-26 regular-season action
python3 tools/synth_game.py cdnnba_2025.csv 0022501117 tools/data/0022501117-roster.json site/games/0022501117
```

What is real: the five on the floor for each team at every moment, the time of every action, the
spot, shooter, result, assister and blocker of every field-goal attempt, rebounders, steals, fouls
and free throws. What is simulated: everything between those actions. Possessions get a five-man
half-court set (the shortest player at the top, the tallest on the block, the shooter in the spot
nearest where he really shot from), passes every 1.4 to 2.8 s ending with the real assist, off-ball
swaps, man-to-man defence between each man and the rim, transition, box-outs, free-throw line-ups
and substitutes walking to the scorer's table. Players move toward their targets with speed and
acceleration limits (sprint 22 ft/s, 17 while dribbling); the ball is placed in the hands,
dribbled, passed, shot on a ballistic arc to the rim and off it to the rebounder. The script prints
how far shooters were from their real spots before a final small correction (median 0.5 ft).

The cdn.nba.com coordinates: `x`, `y` are percent of 94 and 50 ft; hoops at x = 5.25 and 88.75 ft.
cdn.nba.com and stats.nba.com refuse most cloud hosts; the mirror above is the same data. Rosters in
the play-by-play have no jersey numbers, hence the roster file.

## Data format

### Raw SportVU JSON
`{gameid, gamedate, events:[{eventId, home, visitor, moments:[...]}]}`.
Each moment is `[quarter, unix_ms, game_clock_s, shot_clock_s|null, null, [[team_id, player_id, x, y, z], ...]]`.
The ball is the entry with `team_id == -1` and uses z for height. Court units are feet: x 0–94 along the
length, y 0–50. Hoops are at (5.25, 25) and (88.75, 25), with the rim at z = 10.
Moments repeat across events, so the packer dedupes them by timestamp.

### frames.bin (little-endian, struct of arrays)
```
u32 N
i16 ball[N*3]        x, y, z in hundredths of a foot
i16 pxy[N*10*2]      10 player slots, x, y in hundredths of a foot
u16 gc[N]            game clock, tenths of a second
u16 sc[N]            shot clock, tenths of a second (65535 = none)
u8  pid[N*10]        roster index per slot (255 = empty); home players first, sorted by roster index
u8  q[N]             quarter
```
Every array starts on an even byte offset, so the page reads it with typed-array views (no copy).
The page matches players between frames by roster index when it interpolates, not by slot.

### Why .gz.txt
The artifact host only serves certain extensions and refuses `.bin`. The page fetches the text,
runs `atob`, then `DecompressionStream('gzip')`. Size is 3.4 MB gzipped, 4.6 MB as base64.

### meta.json
`roster[] {id, first, last, jersey, pos, team: 0=home GSW | 1=visitor CLE}`, `shots[] {f, shooter
(roster idx|null), dist ft, q, clock tenths}`, `quarterStart {1..4: frame}`, `fps`, `frames`.

## How the page works (site/index.html)

- `fetch('meta.json')`, then a streaming fetch of `frames.gz.txt` that shows a progress bar.
- `t` is a float frame cursor that advances by `dt*25*speed`. Positions interpolate between `floor(t)`
  and the next frame, but only when the quarter is the same and the game clock moved less than 0.5 s,
  so it never blends across dead-ball gaps.
- Scene: canvas-generated wood texture, court lines as one `LineSegments`, glass backboards, rims and
  stanchions. Players are a cylinder plus a sphere head plus a jersey-number sprite. The ball is a
  sphere with a 30-frame trail line, and a directional light casts shadows.
- Cameras: OrbitControls, with presets that fly over 900 ms (broadcast, overhead, baseline) and
  a follow-ball mode (the default). Follow mode moves the target and the camera by the same smoothed
  delta. On a portrait screen the cameras look down more steeply, so the extra height shows court.
- Ball handler: the nearest player within 3.5 ft while the ball is below 8.5 ft.
- Timeline: hidden range input under a custom track, with shot ticks in the shooter's team color and
  quarter marks. (The lineup and shot-list cards under the player were removed to give the court
  the whole screen on phones.)
- Keys: Space plays or pauses; Left and Right step 5 s.
- Fonts come from Google Fonts (Barlow, Barlow Condensed). three.js and OrbitControls come from
  jsdelivr, pinned to 0.128.0.
- Artifact host rules that matter: no fetch to other hosts (so no direct ESPN calls from the page),
  scripts only from allowlisted CDNs, and `.bin` files are refused.

## Shot detection (tools/pack.py)

A frame is a candidate when the ball is at a local maximum above 11 ft and, within the next 40 frames,
it comes within 2.2 ft horizontally of a rim at 8.5–12.5 ft. The release frame is found by walking back
while the ball is still rising above 6.5 ft. The shooter is the nearest player at release (within 4 ft).
Detections are skipped if they are within 3 s of the previous one in real time, or within 1.5 s of game
clock in the same quarter (this removes duplicates). The result is **148 attempts**.

Known limits:
- No made/missed flag and no score. The SportVU file has no play-by-play text.
- Free throws are counted as attempts.
- Quick tip-ins can be dropped by the 1.5 s dedupe.
- The shooter can be wrong in crowded paint plays.

## Ideas for next steps

1. **Merge play-by-play** for this game (NBA stats `playbyplayv2` for game id `0021500438`, or ESPN).
   SportVU `eventId` matches play-by-play `EVENTNUM`. That would give real make/miss, score, assists
   and descriptions, and could replace the heuristic shot detection.
2. **Live mode**: poll ESPN's summary endpoint for a current game through a small proxy (CORS, plus
   the artifact can't fetch other hosts). Draw shot arcs from x/y on the same court. Note that ESPN's raw
   coordinates need remapping; see sportsdataverse/hoopR PR #106.
3. **Game picker** across the other ~630 games. Pack each one to its own `frames-<id>.gz.txt`, or
   ship one quarter per file to cut load time.
4. **NFL version** from the Big Data Bowl tracking CSVs (10 Hz, x/y/speed/orientation per player per
   play): a 120×53.3 yd field, 22 players, play-by-play picker.
5. Polish: player facing direction from velocity, simple running animation, a shot-chart heatmap
   overlay, a speed and distance HUD per player.

## Testing

```bash
pip install playwright && python3 -m playwright install chromium   # or set CHROME=/path/to/chrome
mkdir -p vendor && (cd vendor && npm pack three@0.128.0 && tar xzf three-0.128.0.tgz)
python3 tools/test.py        # serves site/ on :8765, routes CDN requests to vendor/, writes screenshots/s1..s5.png
```
WebGL runs headless through SwiftShader (`--use-angle=swiftshader --enable-unsafe-swiftshader`).
The only expected console error is the aborted Google Fonts request.

## Data credit
SportVU tracking logs: STATS LLC / NBA, as mirrored at https://github.com/linouk23/NBA-Player-Movements.
2025-26 play-by-play: NBA.com (personal, non-commercial use with attribution under its terms), via
https://github.com/shufinskiy/nba_data. Jersey numbers and positions: the 2025-26 Warriors and
Cavaliers season articles on Wikipedia.
