import json, sys, struct, math
import numpy as np

src, outdir = sys.argv[1], sys.argv[2]
d = json.load(open(src))
ev0 = d['events'][0]
home, vis = ev0['home'], ev0['visitor']
HOME_ID, VIS_ID = home['teamid'], vis['teamid']

roster, ridx = [], {}
for team_i, t in ((0, home), (1, vis)):
    for p in t['players']:
        ridx[p['playerid']] = len(roster)
        roster.append({'id': p['playerid'], 'first': p['firstname'], 'last': p['lastname'],
                       'jersey': p['jersey'], 'pos': p['position'], 'team': team_i})

frames = {}
for ev in d['events']:
    for m in ev['moments']:
        ts = m[1]
        if ts in frames or len(m[5]) < 1:
            continue
        frames[ts] = m
keys = sorted(frames)
N = len(keys)
q = np.zeros(N, np.uint8)
gc = np.zeros(N, np.uint16)
sc = np.full(N, 65535, np.uint16)
ball = np.zeros((N, 3), np.int16)
pid = np.full((N, 10), 255, np.uint8)
pxy = np.zeros((N, 10, 2), np.int16)

for i, ts in enumerate(keys):
    m = frames[ts]
    q[i] = m[0]
    gc[i] = int(round(m[2] * 10)) if m[2] is not None else 0
    if m[3] is not None:
        sc[i] = int(round(m[3] * 10))
    ents = m[5]
    b = [e for e in ents if e[0] == -1]
    if b:
        ball[i] = [round(b[0][2] * 100), round(b[0][3] * 100), round(b[0][4] * 100)]
    elif i:
        ball[i] = ball[i - 1]
    ps = [e for e in ents if e[0] != -1 and e[1] in ridx]
    ps.sort(key=lambda e: ridx[e[1]])
    for j, e in enumerate(ps[:10]):
        pid[i, j] = ridx[e[1]]
        pxy[i, j] = [round(e[2] * 100), round(e[3] * 100)]

# shot detection: ball apex above 11 ft, then near a rim at rim height within 1.6 s
HOOPS = [(5.25, 25.0), (88.75, 25.0)]
bx, by, bz = ball[:, 0] / 100, ball[:, 1] / 100, ball[:, 2] / 100
shots, last = [], -9999
for i in range(5, N - 45):
    if bz[i] < 11 or not (bz[i] >= bz[i - 1] and bz[i] >= bz[i + 1]):
        continue
    if i - last < 75 or keys[i] - keys[i - 5] > 400:
        continue
    hit = None
    for k in range(i, min(N, i + 40)):
        for h, (hx, hy) in enumerate(HOOPS):
            if math.hypot(bx[k] - hx, by[k] - hy) < 2.2 and 8.5 < bz[k] < 12.5:
                hit = (k, h)
                break
        if hit:
            break
    if not hit:
        continue
    # release frame: walk back while ball rising and above 7 ft
    r = i
    while r > 0 and bz[r - 1] < bz[r] and bz[r - 1] > 6.5 and i - r < 40:
        r -= 1
    # shooter = closest player at release
    best, bd = None, 1e9
    for j in range(10):
        if pid[r, j] == 255:
            continue
        dd = math.hypot(pxy[r, j, 0] / 100 - bx[r], pxy[r, j, 1] / 100 - by[r])
        if dd < bd:
            bd, best = dd, int(pid[r, j])
    if shots and shots[-1]['q'] == int(q[r]) and abs(shots[-1]['clock'] - int(gc[r])) < 15:
        last = i
        continue
    hx, hy = HOOPS[hit[1]]
    dist = math.hypot(bx[r] - hx, by[r] - hy)
    shots.append({'f': int(r), 'shooter': best if bd < 4 else None,
                  'dist': round(dist, 1), 'q': int(q[r]), 'clock': int(gc[r])})
    last = i

qstart = {}
for i in range(N):
    qstart.setdefault(int(q[i]), i)

meta = {'gameid': d['gameid'], 'date': d['gamedate'], 'fps': 25, 'frames': N,
        'home': {'name': home['name'], 'abbr': home['abbreviation']},
        'visitor': {'name': vis['name'], 'abbr': vis['abbreviation']},
        'roster': roster, 'shots': shots, 'quarterStart': qstart}

with open(outdir + '/frames.bin', 'wb') as f:
    f.write(struct.pack('<I', N))
    for arr in (ball, pxy, gc, sc, pid, q):
        f.write(np.ascontiguousarray(arr).tobytes())
json.dump(meta, open(outdir + '/meta.json', 'w'), separators=(',', ':'))
print(N, 'frames', len(shots), 'shots', qstart)
