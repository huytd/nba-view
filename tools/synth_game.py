#!/usr/bin/env python3
"""Rebuild a game for the replay from its play-by-play: ten players and the ball at 25 frames a second.

No player tracking is public after 2015-16, so this reconstructs it. From the play-by-play it takes
what is known: the time of every action, the spot of every field-goal attempt, who shot, assisted,
blocked, rebounded, stole the ball, was fouled and went to the line, and every substitution. All
movement between those actions is simulated: a five-man half-court offence that passes around the
arc and swaps spots, man-to-man defence between each man and the basket, transition after rebounds
and steals, crashing the boards, free-throw line-ups and substitutes walking to the scorer's table.

The output has the same format as the tracked 2015 game (meta.json and frames.gz.txt), so the
replay page animates it the same way.

usage: synth_game.py PBP GAME_ID ROSTER_JSON OUT_DIR
  PBP          cdnnba_2025.csv from https://github.com/shufinskiy/nba_data (a mirror of the
               cdn.nba.com play-by-play), or a JSON list of that file's rows for the game
  ROSTER_JSON  {personId: {first, last, jersey, pos}} for everyone who appears
"""
import base64, csv, gzip, json, math, os, random, re, struct, sys
import numpy as np

FPS = 25
DT = 1.0 / FPS
HOOPS = np.array([[5.25, 25.0], [88.75, 25.0]])
HEIGHT = {'G': 6.35, 'F': 6.7, 'C': 6.95}
TABLE = np.array([47.0, -2.0])          # scorer's table, off the y = 0 sideline
G = 32.2                                 # gravity, ft/s^2
rng = random.Random(2026)


def height(pos):
    parts = [k for k in re.split(r'[-/]', pos or 'F') if k]
    return sum(HEIGHT.get(k, 6.6) for k in parts) / len(parts)


def clock_s(s):
    m = re.match(r'PT(\d+)M([\d.]+)S', s or '')
    return int(m[1]) * 60 + float(m[2]) if m else None


def num(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def smoothstep(a, b, x):
    u = min(1.0, max(0.0, (x - a) / (b - a))) if b != a else float(x >= b)
    return u * u * (3 - 2 * u)


def unit(v):
    n = np.hypot(v[0], v[1])
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


# --- play-by-play ------------------------------------------------------------------------------
def load_actions(path, gid):
    gid = str(int(gid))
    if path.endswith('.json'):
        rows = json.load(open(path))
    else:
        csv.field_size_limit(1 << 30)
        with open(path, newline='', encoding='utf-8') as fh:
            rows = [r for r in csv.DictReader(fh) if r['gameId'] and str(num(r['gameId'])) == gid]
    rows = [r for r in rows if str(num(r['gameId'])) == gid]
    rows.sort(key=lambda r: (num(r['period']), float(r['orderNumber'] or r['actionNumber'])))
    tri = {}
    for r in rows:
        if r['teamId'] and r['teamTricode']:
            tri[num(r['teamId'])] = r['teamTricode']
    # home team: whose points move scoreHome
    home = None
    sh = 0
    for r in rows:
        s = num(r['scoreHome'])
        if s > sh and r['teamTricode']:
            home = r['teamTricode']
            break
        sh = s
    acts = []
    for r in rows:
        x = r.get('x')
        has_xy = x not in (None, '', 'nan') and r.get('y') not in (None, '', 'nan')
        desc = r['description'] or ''
        acts.append(dict(
            p=num(r['period']), c=clock_s(r['clock']), type=r['actionType'], sub=(r['subType'] or '').lower(),
            team=r['teamTricode'] or None, pid=num(r['personId']), desc=desc,
            poss=tri.get(num(r['possession'])), made=not desc.upper().startswith('MISS'),
            ast=num(r['assistPersonId']), blk=num(r['blockPersonId']), stl=num(r['stealPersonId']),
            drawn=num(r['foulDrawnPersonId']), won=num(r['jumpBallWonPersonId']),
            lost=num(r['jumpBallLostPersonId']), rec=num(r['jumpBallRecoverdPersonId']),
            xy=np.array([float(r['x']) * 0.94, float(r['y']) * 0.5]) if has_xy else None,
            dist=float(r['shotDistance']) if r.get('shotDistance') not in (None, '', 'nan') else None,
            name=r['playerNameI'] or ''))
    teams = sorted(set(a['team'] for a in acts if a['team']))
    away = [t for t in teams if t != home][0]
    return acts, home, away


def team_of_players(acts):
    t = {}
    for a in acts:
        if a['pid'] and a['team']:
            t.setdefault(a['pid'], a['team'])
    return t


def starters(acts, team_of, teams):
    """The five of each team at the start of each period: players who act in the period before
    being substituted in. Gaps are filled from the five who ended the previous period."""
    out, prev_end = {}, None
    for p in sorted(set(a['p'] for a in acts)):
        A = [a for a in acts if a['p'] == p]
        st = {t: [] for t in teams}
        came_in = set()
        for a in A:
            if a['type'] == 'substitution' and a['sub'] == 'in':
                came_in.add(a['pid'])
                continue
            for pid in (a['pid'], a['ast'], a['blk'], a['stl'], a['drawn'], a['won'], a['lost'], a['rec']):
                tm = team_of.get(pid)
                if tm and pid not in came_in and pid not in st[tm]:
                    st[tm].append(pid)
        for tm in teams:
            if len(st[tm]) < 5 and prev_end:
                for pid in prev_end[tm]:
                    if len(st[tm]) < 5 and pid not in st[tm] and pid not in came_in:
                        st[tm].append(pid)
            if len(st[tm]) != 5:
                raise SystemExit(f'period {p} {tm}: found {len(st[tm])} starters {st[tm]}')
        out[p] = st
        # walk the period's substitutions to get its closing five
        cur = {tm: list(v) for tm, v in st.items()}
        for a in A:
            if a['type'] == 'substitution':
                tm = team_of[a['pid']]
                if a['sub'] == 'out' and a['pid'] in cur[tm]:
                    cur[tm].remove(a['pid'])
                elif a['sub'] == 'in' and a['pid'] not in cur[tm]:
                    cur[tm].append(a['pid'])
        prev_end = cur
    return out


# --- the script: when everything happens -------------------------------------------------------
LIVE = {'2pt', '3pt', 'heave', 'turnover', 'rebound'}
FT_SPOT_U = 19.0                      # free-throw line, ft from the baseline


class Script:
    def __init__(s, acts, home, away, team_of, info, starters_):
        s.acts, s.home, s.away, s.team_of, s.info, s.st = acts, home, away, team_of, info, starters_
        s.teams = [home, away]
        s.anchors = []        # (T, period, clock seconds)
        s.periods = []        # [period, T0, T1]
        s.dead = []           # [T0, T1]
        s.ball = []           # ball items, in time order
        s.poss = []           # formation windows: one per possession
        s.ovr = []            # per-player target overrides
        s.subs = []           # substitutions: dict(t0, deadline, out, inn, team)
        s.shots = []          # every shot, for meta.json and checks
        s.sc_events = []      # (T, kind, team) for the shot clock
        s.ft_spells = []      # free-throw spells, when the shot clock is blank
        s.attack = s.find_attack()

    # which basket (0 = x small, 1 = x large) each team attacks in each half, from its shots
    def find_attack(s):
        votes = {t: [[0, 0], [0, 0]] for t in s.teams}
        for a in s.acts:
            if a['type'] in ('2pt', '3pt') and a['xy'] is not None and a['team']:
                votes[a['team']][0 if a['p'] <= 2 else 1][0 if a['xy'][0] < 47 else 1] += 1
        att = {}
        for t in s.teams:
            att[t] = [0 if v[0] > v[1] else 1 for v in votes[t]]
        return att

    def basket(s, team, p):
        return s.attack[team][0 if p <= 2 else 1]

    def H(s, pid):
        return height(s.info[pid]['pos'])

    # world point from (u, v): u ft from basket b's baseline toward midcourt, v ft to the side
    @staticmethod
    def W(b, u, v):
        return np.array([u, 25.0 + v]) if b == 0 else np.array([94.0 - u, 25.0 - v])

    def anchor(s, T, p, c):
        if s.anchors and s.anchors[-1][1] == p and s.anchors[-1][0] > T:
            T = s.anchors[-1][0]
        s.anchors.append((T, p, c))

    def add_ovr(s, pid, t0, t1, pt=None, prio=1, kind='pt', vmax=None, fn=None):
        s.ovr.append(dict(pid=pid, t0=t0, t1=t1, pt=None if pt is None else np.array(pt, float), prio=prio,
                          kind=kind, vmax=vmax, fn=fn))

    @staticmethod
    def flight_time(kind, d):
        if kind == 'ft':
            return 0.95
        if kind == 'dunk':
            return 0.2
        if kind == 'heave':
            return 2.0
        if kind == 'layup':
            return 0.5 + 0.02 * d
        return 0.8 + 0.017 * d

    @staticmethod
    def shot_kind(a, d):
        st = a['sub']
        if a['type'] == 'heave':
            return 'heave'
        if 'dunk' in st:
            return 'dunk'
        if d < 6 and ('layup' in st or 'tip' in st or 'hook' in st or 'finger' in a['desc'].lower()):
            return 'layup'
        return 'jump'

    def build(s):
        T = 0.0
        acts = s.acts
        for p in sorted(set(a['p'] for a in acts)):
            A = [a for a in acts if a['p'] == p]
            T = s.build_period(p, A, T)
        s.T_end = T
        s.ball.sort(key=lambda it: it['t'])

    # --- one period ---
    def build_period(s, p, A, T):
        lineup = {tm: list(s.st[p][tm]) for tm in s.teams}
        s.lineup = lineup
        T0 = T
        s.periods.append([p, T0, None])
        s.p = p
        s.anchor(T0, p, 720.0)
        s.cur = T0
        s.aT, s.aC = T0, 720.0          # clock anchor while running
        s.running = False
        s.dead_open = None
        s.last = None                   # last live event: dict(kind, t, ...)
        s.ball_team = None
        s.pos = None                    # open possession plan
        s.pending_inbound = None
        # who starts with the ball
        first_tip = next((a for a in A if a['type'] == 'jumpball' and a['c'] >= 690), None) if p == 1 else None
        if first_tip:
            s.dead_open = dict(t0=T0, c=720.0, items=[], start='tip', tip=first_tip, period_start=True)
        else:
            first = next((a for a in A if a['type'] in ('2pt', '3pt', 'turnover', 'heave')), None)
            team = first['team'] if first else s.home
            s.dead_open = dict(t0=T0, c=720.0, items=[], start='inbound', poss=team, next_team=team, base=True, period_start=True)
        for a in A:
            if a['type'] in ('period',) and a['sub'] == 'start':
                continue
            if a is first_tip:
                continue
            if a['type'] in ('game', 'steal', 'block'):
                continue
            if a['type'] == 'period' and a['sub'] == 'end':
                s.end_period(a)
                continue
            s.action(a)
        T1 = s.periods[-1][2]
        return T1 + DT

    def t_clock(s, c):
        return s.aT + (s.aC - c)

    def action(s, a):
        typ = a['type']
        is_team_reb = typ == 'rebound' and not a['pid']
        live = typ in LIVE and not is_team_reb and not (typ == 'turnover' and not a['stl'])
        if typ == 'rebound' and is_team_reb:
            # a team rebound between two free throws is bookkeeping; otherwise the ball went out
            if s.dead_open and s.dead_open.get('fts') and not s.dead_open['fts'][-1]['last']:
                return
        if live:
            s.live_action(a)
        else:
            s.dead_action(a)

    # --- live actions: shots, rebounds by a player, turnovers with a steal ---
    def live_action(s, a):
        c = a['c']
        if s.dead_open:
            if a['type'] == 'rebound' and s.dead_open.get('fts'):
                # missed last free throw, then a rebound: the clock starts when it is touched
                c0 = s.dead_open['c']
                t_rim, t_min = s.close_dead(rebound=True)
                s.anchor(t_rim, s.p, c0)
                s.aT, s.aC = t_rim, c0
                t = max(t_min, s.t_clock(c))
                s.anchor(t, s.p, c)
                s.aT, s.aC = t, c
                s.running = True
                s.rebound(a, t)
                return
            s.close_dead()
        if s.pending_inbound and a['type'] != 'rebound':
            s.do_pending_inbound(a)
        t_nat = s.t_clock(c)
        gap = s.min_gap(a)
        t = max(t_nat, s.cur + gap)
        s.anchor(t, s.p, c)
        s.aT, s.aC = t, c
        s.running = True
        if a['type'] in ('2pt', '3pt', 'heave'):
            s.shot(a, t)
        elif a['type'] == 'rebound':
            s.rebound(a, t)
        elif a['type'] == 'turnover':
            s.steal(a, t)

    def min_gap(s, a):
        L = s.last
        if L is None:
            return 0.5
        if a['type'] == 'rebound':
            if L['kind'] == 'shot':
                return L['fl'] + (0.9 if L.get('blk') else 0.45)
            return 0.5
        if a['type'] in ('2pt', '3pt', 'heave'):
            spot = a['xy'] if a['xy'] is not None else None
            if L['kind'] == 'reb' and L.get('off'):
                return 0.75
            start = s.pos['start_xy'] if s.pos else None
            if spot is not None and start is not None:
                return max(1.2, np.hypot(*(spot - start)) / 17.0 + 0.9)
            return 1.5
        return 0.9

    def open_possession(s, team, t, holder, kind, start_xy):
        """A new possession for `team`, with `holder` catching or holding the ball at `t`."""
        s.close_possession_plan(None)
        s.ball_team = team
        b = s.basket(team, s.p)
        s.pos = dict(team=team, b=b, t0=t, holder=holder, kind=kind, start_xy=np.array(start_xy, float),
                     off=list(s.lineup[team]), defn=list(s.lineup[s.other(team)]))
        s.sc_events.append((t, 'off' if kind == 'offreb' else 'new', team))

    def other(s, team):
        return s.away if team == s.home else s.home

    def close_possession_plan(s, end):
        """Plan the passes of the open possession, now that its end is known, and add its formation
        window. end: dict(kind='shot'|'to'|'dead'|'end', t, pid, ast, L, shot_kind, catch)"""
        P = s.pos
        if P is None:
            return
        s.pos = None
        t0, holder = P['t0'], P['holder']
        te = end['t'] if end else t0 + 0.5
        team, b = P['team'], P['b']
        off = [x for x in P['off'] if x in s.lineup[team]] or P['off']
        defn = [x for x in P['defn'] if x in s.lineup[s.other(team)]] or P['defn']
        # slots by height: the shortest at the top, the tallest on the block
        order = sorted(off, key=lambda x: (s.H(x), x))
        mirror = rng.choice([1, -1])
        slots_uv = [(30.0, 0.0), (23.0, 17.0), (23.0, -17.0), (3.5, 21.5), (8.0, -8.5)]
        if rng.random() < 0.3:
            slots_uv[4] = (3.5, -21.5)
        slot = {pid: (u, v * mirror) for pid, (u, v) in zip(order, slots_uv)}
        if end and end['kind'] == 'shot' and end['pid'] in slot:
            S_ = end['pid']
            near = min(slot, key=lambda q: np.hypot(*(s.W(b, *slot[q]) - end['L'])))
            slot[S_], slot[near] = slot[near], slot[S_]
        dorder = sorted(defn, key=lambda x: (s.H(x), x))
        match = {d: o for d, o in zip(dorder, order)}
        # --- who catches the ball when ---
        # The end of the possession fixes the last catches: the shooter (after the passer, if he was
        # assisted), or whoever turned it over or was fouled. Earlier passes fill the time before.
        catches = []                     # (t, pid) after the possession's first holder
        chain = []
        if end and end['kind'] == 'shot':
            S, A_ = end['pid'], end.get('ast')
            assisted = bool(A_ and A_ in off and A_ != S)
            if end['shot_kind'] in ('layup', 'dunk') and assisted:
                hold_s = rng.uniform(0.35, 0.7)
            elif assisted:
                hold_s = rng.uniform(0.55, 1.1)
            else:
                hold_s = rng.uniform(1.5, 3.0)      # an isolation or a drive: he works with it
            chain = [(te - hold_s, S)]
            if assisted:
                chain.insert(0, (chain[0][0] - rng.uniform(1.0, 2.0), A_))
        elif end and end['kind'] in ('to', 'dead') and end.get('pid') in off:
            chain = [(te - rng.uniform(0.8, 1.8), end['pid'])]
        # fit the chain after the first holder's catch: the last link is squeezed in, earlier ones
        # move up to a second before the next or are dropped
        lo = t0 + 0.75
        if chain:
            tl, pl = chain[-1]
            tl = min(max(tl, lo), te - 0.5) if te - 0.5 > lo else t0 + 0.5 * (te - t0)
            kept = [(tl, pl)]
            for tc, pid in reversed(chain[:-1]):
                tn = min(tc, kept[0][0] - 1.0)
                if tn >= lo:
                    kept.insert(0, (tn, pid))
            chain = kept
        free_from = t0 + 0.5
        # bring the ball up: a big who got it outlets to the point guard, who dribbles it up
        backcourt = P['kind'] in ('defreb', 'inbound_base', 'tip', 'steal')
        g0 = order[0]
        first_chain = chain[0][0] if chain else te
        if backcourt and holder != g0 and s.H(holder) > 6.5 and first_chain - t0 > 3.0 and g0 != (chain[0][1] if chain else None):
            tc = t0 + rng.uniform(1.2, 1.6)
            catches.append((tc, g0))
            free_from = tc + rng.uniform(2.5, 4.0) if P['kind'] != 'steal' else tc + 1.0
        elif backcourt:
            free_from = t0 + rng.uniform(2.0, 3.5)
        cur = catches[-1][1] if catches else holder
        prev = None
        tlim = first_chain - 1.4
        tt = max(free_from, (catches[-1][0] if catches else t0) + 1.0)
        while True:
            tt += rng.uniform(1.4, 2.8)
            if tt > tlim:
                break
            want = chain[0][1] if chain else None
            cands = [x for x in off if x != cur and x != prev and x != want]
            if not cands:
                break
            nxt = rng.choice(cands)
            catches.append((tt, nxt))
            prev, cur = cur, nxt
        for tc, pid in chain:
            if pid == cur:
                continue
            last_t = catches[-1][0] if catches else t0
            catches.append((min(max(tc, last_t + 0.9), max(last_t + 0.3, te - 0.5)), pid))
            cur = pid
        # ball items: passes and holds
        for tc, pid in catches:
            s.ball.append(dict(t=tc, kind='pass', to=pid, team=team))
            s.ball.append(dict(t=tc, kind='hold', pid=pid, style='auto', team=team))
        # swaps of off-ball players, every few seconds in the half court
        swaps = []
        ts = free_from + rng.uniform(1.0, 3.0)
        while ts < te - 1.5:
            busy = {pid for tc, pid in catches if abs(tc - ts) < 1.5}
            if end and end['kind'] == 'shot':
                busy.add(end['pid'])
            cand = [x for x in off if x not in busy]
            if len(cand) >= 2:
                x1, x2 = rng.sample(cand, 2)
                swaps.append((ts, x1, x2))
            ts += rng.uniform(3.5, 6.5)
        win = dict(t0=P.get('wt0', t0 - 0.2), t1=te, team=team, b=b, slot=slot, match=match, swaps=swaps,
                   off=off, defn=defn, holds=[(t0, holder)] + catches, shot=None)
        if end and end['kind'] == 'shot':
            win['shot'] = dict(t=te, pid=end['pid'], L=end['L'], catch=(catches[-1][0] if catches and catches[-1][1] == end['pid'] else t0))
        s.poss.append(win)

    def shot(s, a, t):
        team, S = a['team'], a['pid']
        if not S:       # a team heave with nobody named: the point guard throws it
            S = min(s.lineup[team], key=lambda x: (s.H(x), x))
        b = s.basket(team, s.p)
        L = a['xy']
        if L is None:      # heave: from the backcourt
            L = s.W(b, 70.0, rng.uniform(-10, 10))
        hb = int(np.argmin([np.hypot(*(L - h)) for h in HOOPS]))
        if a['type'] != 'heave':
            b = hb
        d = float(np.hypot(*(L - HOOPS[b])))
        kind = s.shot_kind(a, d)
        fl = s.flight_time(kind, d)
        if not s.pos or s.pos['team'] != team:
            s.open_possession(team, max(s.cur, t - 2.0), S, 'loose', L)
        s.close_possession_plan(dict(kind='shot', t=t, pid=S, ast=a['ast'], L=L, shot_kind=kind))
        it = dict(t=t, kind='shot', pid=S, L=L, made=a['made'], shot_kind=kind, b=b, fl=fl, blk=a['blk'], team=team)
        s.ball.append(it)
        s.shots.append(dict(t=t, pid=S, L=L, d=d, p=s.p, made=a['made'], kind=kind, b=b))
        # shooter goes to the spot; the blocker or the nearest defender contests
        # (the possession's window was just closed above, so it is the last one)
        t_go = max(t - 3.0, s.poss[-1]['t0'] + 0.5)
        s.add_ovr(S, min(t_go, t - 0.8), t + 0.35, L, prio=3, kind='shooter')
        if a['blk']:
            s.add_ovr(a['blk'], t - 0.9, t + 0.4, None, prio=3, kind='contest', fn=('contest', S, b))
        s.last = dict(kind='shot', t=t, fl=fl, made=a['made'], team=team, b=b, blk=a['blk'], item=it)
        s.cur = t
        if a['made']:
            s.ball_team = s.other(team)
            s.pending_inbound = dict(team=s.other(team), b=b, t_ready=t + fl + 1.2)
        else:
            s.rebound_window = dict(t0=t + 0.2, team=team, b=b, shooter=S, d=d)

    def rebound(s, a, t):
        R, team = a['pid'], a['team']
        L = s.last or {}
        b = L.get('b', s.basket(team, s.p))
        off = a['sub'] == 'offensive' or (L.get('team') == team)
        hoop = HOOPS[b]
        # where it comes down: long off threes, short off layups
        d = getattr(s, 'rebound_window', {}).get('d', 10.0) if getattr(s, 'rebound_window', None) else 10.0
        r = rng.uniform(7, 14) if d > 22 else rng.uniform(3.5, 9) if d > 6 else rng.uniform(3, 7)
        ang = rng.uniform(-1.3, 1.3)
        dirc = np.array([math.cos(ang), math.sin(ang)]) * (1 if b == 0 else -1)
        spot = hoop + dirc * r
        spot[0] = min(max(spot[0], 3.0), 91.0)
        spot[1] = min(max(spot[1], 3.0), 47.0)
        rw = getattr(s, 'rebound_window', None)
        if rw:
            s.crash(rw, t, R, spot)
            s.rebound_window = None
        s.add_ovr(R, (rw['t0'] if rw else t - 1.0), t + 0.3, spot, prio=4, kind='rebounder')
        s.ball.append(dict(t=t, kind='hold', pid=R, style='auto', team=team, reb=True))
        s.last = dict(kind='reb', t=t, off=off, team=team)
        s.cur = t
        s.pending_inbound = None
        s.open_possession(team, t, R, 'offreb' if off else 'defreb', spot)
        s.pos['wt0'] = t + 0.1

    def crash(s, rw, t, R, spot):
        """Between a missed shot and its rebound: the defence boxes out, two bigs crash."""
        hoop = HOOPS[rw['b']]
        shoot_team = rw['team']
        for tm in s.teams:
            for pid in s.lineup[tm]:
                if pid == R:
                    continue
                if tm != shoot_team:
                    s.add_ovr(pid, rw['t0'], t + 0.2, None, prio=2, kind='boxout', fn=('box', rw['b']))
        bigs = sorted([x for x in s.lineup[shoot_team] if x != rw['shooter'] and x != R], key=lambda x: -s.H(x))[:2]
        for pid in bigs:
            s.add_ovr(pid, rw['t0'], t + 0.2, None, prio=2, kind='crash', fn=('ring', rw['b'], 5.0))

    def steal(s, a, t):
        P, X = a['pid'], a['stl']
        team = s.team_of.get(X, s.other(a['team']))
        if not s.pos or s.pos['team'] != a['team']:
            s.open_possession(a['team'], max(s.cur, t - 2.0), P, 'loose', HOOPS[s.basket(a['team'], s.p)])
        s.close_possession_plan(dict(kind='to', t=t, pid=P))
        s.ball.append(dict(t=t, kind='steal', frm=P, to=X, team=team))
        s.ball.append(dict(t=t + 0.35, kind='hold', pid=X, style='auto', team=team))
        # the stealer jumps the passing lane to the ball handler
        s.add_ovr(X, t - 1.5, t + 0.3, None, prio=3, kind='contest', fn=('jump', P))
        s.last = dict(kind='steal', t=t, team=team)
        s.cur = t + 0.35
        b = s.basket(a['team'], s.p)
        s.open_possession(team, t + 0.35, X, 'steal', s.W(b, 25.0, 0.0))
        s.pos['wt0'] = t + 0.2

    # --- dead balls: fouls, out of bounds, timeouts, substitutions, free throws ---
    def dead_action(s, a):
        c = a['c']
        if not s.dead_open or c < s.dead_open['c'] - 1e-6:
            if s.dead_open:
                s.close_dead()
            t_nat = s.t_clock(c)
            gap = 0.3
            if s.last and s.last['kind'] == 'shot':
                gap = s.last['fl'] + 0.5
            t = max(t_nat, s.cur + gap)
            s.anchor(t, s.p, c)
            s.aT, s.aC = t, c
            s.running = False
            s.dead_open = dict(t0=t, c=c, items=[])
            s.cur = t
            # whoever has the ball now: the possession ends here
            if s.pos:
                end_pid = a['pid'] if a['type'] in ('turnover',) else (a['drawn'] or None)
                s.close_possession_plan(dict(kind='dead', t=t, pid=end_pid))
            if a['type'] == 'turnover' and ('out-of-bounds' in a['sub'] or 'bad pass' in a['sub'] or 'lost ball' in a['sub']):
                s.ball.append(dict(t=t, kind='oob', frm=a['pid'], team=a['team']))
            if s.pending_inbound:
                s.dead_open['after_make'] = True
                s.pending_inbound = None
            if getattr(s, 'rebound_window', None):
                s.rebound_window = None
        D = s.dead_open
        D['items'].append(a)
        nt = D.get('next_team') or s.ball_team
        if a['type'] == 'turnover' and a['team']:
            nt = s.other(a['team'])
        elif a['type'] == 'rebound' and a['team']:
            nt = a['team']
        elif a['type'] == 'jumpball' and a['rec'] in s.team_of:
            nt = s.team_of[a['rec']]
        elif a['type'] == 'freethrow' and a['team'] and 'technical' not in a['desc'].lower():
            nt = s.other(a['team']) if a['made'] else a['team']
        D['next_team'] = nt
        if a['type'] == 'freethrow':
            n_of = re.search(r'(\d) of (\d)', a['sub'])
            k, n = (int(n_of[1]), int(n_of[2])) if n_of else (1, 1)
            tech = 'technical' in a['desc'].lower() or 'technical' in a['sub']
            D.setdefault('fts', []).append(dict(a=a, k=k, n=n, last=k == n, tech=tech, made=a['made']))
        elif a['type'] == 'substitution':
            D.setdefault('subs', []).append(a)
        elif a['type'] == 'jumpball' and a['rec']:
            D['jump'] = a

    def close_dead(s, rebound=False):
        """Lay out an open dead-ball spell: substitutions, free throws, then the throw-in."""
        D = s.dead_open
        s.dead_open = None
        t0, c = D['t0'], D['c']
        t = t0
        subs = []
        for a in D.get('subs', []):
            if a['sub'] == 'out':
                subs.append([a, None])
        for a in D.get('subs', []):
            if a['sub'] == 'in':
                for pr in subs:
                    if pr[1] is None and s.team_of.get(pr[0]['pid']) == s.team_of.get(a['pid']):
                        pr[1] = a
                        break
        has_subs = bool(subs)
        for o, i in subs:
            if i is None:
                continue
            tm = s.team_of[o['pid']]
            if o['pid'] in s.lineup[tm]:
                s.lineup[tm][s.lineup[tm].index(o['pid'])] = i['pid']
            s.subs.append(dict(t0=t0 + 0.3, deadline=t0 + 4.2, out=o['pid'], inn=i['pid'], team=tm))
            s.add_ovr(o['pid'], t0 + 0.3, t0 + 5.0, TABLE + np.array([rng.uniform(-3, 3), 0.0]), prio=6, kind='subout', vmax=13.0)
        fts = D.get('fts', [])
        tip = D.get('start') == 'tip'
        if tip:
            t = s.tip(D, t0)
            s.dead.append([t0, t])
            s.anchor(t, s.p, c)
            s.aT, s.aC = t, c
            s.cur = t + 0.8
            return t
        if fts:
            lead = next((f for f in fts if not f['tech']), fts[0])
            shooter = lead['a']['pid']
            team = s.team_of.get(shooter, lead['a']['team'])
            b = s.basket(team, s.p)
            spot = s.W(b, FT_SPOT_U, 0.0)
            t_ft = t0 + (8.0 if has_subs else 7.0)
            tech_only = all(f['tech'] for f in fts)
            layout_t0 = t0 + (2.5 if has_subs else 0.4)
            t_last = t_ft + 3.8 * (len(fts) - 1)
            if not tech_only:
                s.ft_layout(team, b, shooter, layout_t0, t_last + 0.7)
            else:
                for tm in s.teams:
                    for pid in s.lineup[tm]:
                        if pid != shooter:
                            s.add_ovr(pid, t0, t_last + 0.7, None, prio=2, kind='stand')
            for k, f in enumerate(fts):
                tf = t_ft + 3.8 * k
                sh = f['a']['pid']
                spot_k = s.W(s.basket(s.team_of.get(sh, team), s.p), FT_SPOT_U, 0.0)
                s.add_ovr(sh, t0 + 0.3, tf + 0.6, spot_k, prio=6, kind='ftshooter', vmax=14.0)
                tc = tf - (2.2 if k == 0 else 1.4)
                s.ball.append(dict(t=tc, kind='toss', pid=sh, dur=0.9 if k == 0 else 0.7, team=team))
                s.ball.append(dict(t=tc, kind='hold', pid=sh, style='ft', team=team))
                fb = s.basket(s.team_of.get(sh, team), s.p)
                it = dict(t=tf, kind='shot', pid=sh, L=spot_k, made=f['made'], shot_kind='ft', b=fb, fl=0.95, blk=0, team=team)
                s.ball.append(it)
                s.shots.append(dict(t=tf, pid=sh, L=spot_k, d=FT_SPOT_U - 5.25, p=s.p, made=f['made'], kind='ft', b=fb))
            last = fts[-1]
            s.last = dict(kind='shot', t=t_last, fl=0.95, made=last['made'], team=team, b=b, blk=0)
            t = t_last + 0.95
            s.ft_spells.append((t0, t_last + 0.95))
            if rebound:
                s.rebound_window = dict(t0=t_last + 0.3, team=team, b=b, shooter=shooter, d=14.0)
                s.dead.append([t0, t_last + 0.95])
                s.cur = t_last
                return t_last + 0.95, t_last + 1.35
            after_make = last['made'] and not last['tech']
            t_ready = t + 0.6
        else:
            dur = 2.5 + (1.5 if any(a['type'] == 'timeout' for a in D['items']) else 0) + (3.0 if has_subs else 0)
            if D.get('period_start'):
                dur = max(dur, 9.0 if s.p == 3 else 6.0)
            after_make = D.get('after_make', False)
            t_ready = t0 + dur - 1.7
        # the throw-in (or the ball handed to whoever won a held-ball jump)
        team = D.get('next_team') or D.get('poss') or s.ball_team or s.home
        if D.get('jump'):
            J = D['jump']
            rec = J['rec']
            team = s.team_of.get(rec, team)
            t_in = t_ready
            s.ball.append(dict(t=t_in, kind='toss', pid=rec, dur=0.9, team=team))
            s.ball.append(dict(t=t_in, kind='hold', pid=rec, style='auto', team=team))
            s.dead.append([t0, t_in])
            s.anchor(t_in, s.p, c)
            s.aT, s.aC = t_in, c
            s.cur = t_in
            s.last = dict(kind='inbound', t=t_in, team=team)
            s.open_possession(team, t_in, rec, 'side', s.W(s.basket(team, s.p), 35, 0))
            s.pos['wt0'] = t0
            return t_in
        t_in = s.inbound(team, t0, t_ready, base=after_make or D.get('base', False) and D.get('period_start', False))
        s.dead.append([t0, t_in])
        s.anchor(t_in, s.p, c)
        s.aT, s.aC = t_in, c
        s.cur = t_in
        return t_in

    def ft_layout(s, team, b, shooter, t0, t1):
        off = [x for x in s.lineup[team] if x != shooter]
        dfn = list(s.lineup[s.other(team)])
        off.sort(key=lambda x: -s.H(x))
        dfn.sort(key=lambda x: -s.H(x))
        spots_d = [(7.5, 8.7), (7.5, -8.7), (14.0, 8.7), (30.0, 9.0), (30.0, -9.0)]
        spots_o = [(10.9, 8.7), (10.9, -8.7), (31.0, -1.0), (27.0, -19.0)]
        for pid, (u, v) in zip(dfn, spots_d):
            s.add_ovr(pid, t0, t1, s.W(b, u, v), prio=5, kind='lane', vmax=12.0)
        for pid, (u, v) in zip(off, spots_o):
            s.add_ovr(pid, t0, t1, s.W(b, u, v), prio=5, kind='lane', vmax=12.0)

    def inbound(s, team, t0, t_ready, base):
        """Throw-in by `team`: from the baseline under the basket it defends (after a score or at
        the start of a period), else from the far sideline. Returns the catch time."""
        P = s.lineup[team]
        b_att = s.basket(team, s.p)
        b_def = 1 - b_att
        order = sorted(P, key=lambda x: s.H(x))
        receiver, inb = order[0], order[-1] if base else order[2]
        if base:
            spot = s.W(b_def, -2.2, 4.0)
            rspot = s.W(b_def, 15.0, -8.0)
        else:
            x = 47.0 + (rng.uniform(5, 20) if b_att == 1 else -rng.uniform(5, 20))
            spot = np.array([x, 52.2])
            rspot = np.array([x + (7 if b_att == 1 else -7), 41.0])
        t_catch = max(t_ready + 0.8, t0 + 1.5)
        t_rel = t_catch + 0.9
        t_in = t_rel + 0.55
        s.add_ovr(inb, t0, t_rel + 0.3, spot, prio=4, kind='inbounder', vmax=11.0)
        s.add_ovr(receiver, t_rel - 2.0, t_in + 0.2, rspot, prio=4, kind='receiver')
        s.ball.append(dict(t=t_catch, kind='toss', pid=inb, dur=0.8, team=team))
        s.ball.append(dict(t=t_catch, kind='hold', pid=inb, style='hold', team=team))
        s.ball.append(dict(t=t_in, kind='pass', to=receiver, team=team))
        s.ball.append(dict(t=t_in, kind='hold', pid=receiver, style='auto', team=team))
        s.last = dict(kind='inbound', t=t_in, team=team)
        s.open_possession(team, t_in, receiver, 'inbound_base' if base else 'side', rspot)
        s.pos['wt0'] = t0
        return t_in

    def do_pending_inbound(s, a):
        """After a made basket with the clock running: pick up the ball and throw it in."""
        pi = s.pending_inbound
        s.pending_inbound = None
        team = pi['team']
        P = s.lineup[team]
        order = sorted(P, key=lambda x: s.H(x))
        receiver, inb = order[0], order[-1]
        b_def = pi['b']
        spot = s.W(b_def, -2.2, rng.choice([4.0, -4.0]))
        rspot = s.W(b_def, 15.0, rng.choice([8.0, -8.0]))
        t_pick = pi['t_ready']
        t_rel = t_pick + 0.9
        t_in = t_rel + 0.55
        s.add_ovr(inb, t_pick - 1.6, t_rel + 0.3, spot, prio=4, kind='inbounder')
        s.add_ovr(receiver, t_rel - 1.8, t_in + 0.2, rspot, prio=4, kind='receiver')
        s.ball.append(dict(t=t_pick, kind='toss', pid=inb, dur=0.5, team=team))
        s.ball.append(dict(t=t_pick, kind='hold', pid=inb, style='hold', team=team))
        s.ball.append(dict(t=t_in, kind='pass', to=receiver, team=team))
        s.ball.append(dict(t=t_in, kind='hold', pid=receiver, style='auto', team=team))
        s.last = dict(kind='inbound', t=t_in, team=team)
        s.cur = max(s.cur, t_in)
        s.open_possession(team, t_in, receiver, 'inbound_base', rspot)
        s.pos['wt0'] = pi['t_ready'] - 1.6

    def tip(s, D, t0):
        J = D['tip']
        won, lost, rec = J['won'], J['lost'], J['rec']
        t_tip = t0 + 5.0
        tm_w = s.team_of.get(won)
        # the two jumpers in the circle, the rest around it
        for pid, sgn in ((won, -1), (lost, 1)):
            tm = s.team_of.get(pid)
            side = -1 if s.basket(tm, s.p) == 1 else 1     # stand on the side of the basket you defend
            s.add_ovr(pid, t0 - 1, t_tip + 0.3, [47.0 - side * 1.3, 25.0], prio=5, kind='jumper')
        for tm in s.teams:
            side = -1 if s.basket(tm, s.p) == 1 else 1
            others = [x for x in s.lineup[tm] if x not in (won, lost)]
            for k, pid in enumerate(others):
                ang = (k - 1.5) * 0.75
                pt = np.array([47.0 - side * 10.5 * math.cos(ang), 25.0 + 12.0 * math.sin(ang)])
                s.add_ovr(pid, t0 - 1, t_tip + 0.2, pt, prio=5, kind='circle')
        s.ball.append(dict(t=t_tip - 0.9, kind='tip', pid=rec, t_tip=t_tip, team=tm_w))
        s.ball.append(dict(t=t_tip + 0.8, kind='hold', pid=rec, style='auto', team=s.team_of.get(rec)))
        s.last = dict(kind='tip', t=t_tip + 0.8, team=s.team_of.get(rec))
        s.open_possession(s.team_of.get(rec), t_tip + 0.8, rec, 'tip', [47.0, 25.0])
        s.pos['wt0'] = t_tip
        s.sc_events.append((t_tip, 'new', s.team_of.get(rec)))
        return t_tip

    def end_period(s, a):
        if s.dead_open:
            if s.dead_open.get('fts') or s.dead_open.get('subs'):
                s.close_dead()
            else:
                s.dead_open = None
        if s.pending_inbound:
            s.pending_inbound = None
        t_nat = s.t_clock(0.0)
        t = max(t_nat, s.cur + 0.4)
        s.anchor(t, s.p, 0.0)
        s.close_possession_plan(dict(kind='end', t=t))
        rw = getattr(s, 'rebound_window', None)
        if rw:
            s.rebound_window = None
        for tm in s.teams:
            for pid in s.lineup[tm]:
                s.add_ovr(pid, t, t + 3.0, None, prio=7, kind='stand', vmax=6.0)
        s.ball.append(dict(t=t + 1.6, kind='rest_end', team=None))
        T1 = t + 2.5
        s.dead.append([t, T1])
        s.anchor(T1, s.p, 0.0)
        s.periods[-1][2] = T1


# --- the simulation ----------------------------------------------------------------------------
class Sim:
    def __init__(s, S):
        s.S = S
        s.n = int(math.ceil(S.T_end * FPS)) + 1
        s.ovr_by_pid = {}
        for o in sorted(S.ovr, key=lambda o: o['t0']):
            s.ovr_by_pid.setdefault(o['pid'], []).append(o)
        s.ovr_ptr = {pid: 0 for pid in s.ovr_by_pid}
        s.ovr_act = {pid: [] for pid in s.ovr_by_pid}
        s.poss = sorted(S.poss, key=lambda w: w['t0'])
        s.poss_t0 = [w['t0'] for w in s.poss]
        s.dead = sorted(S.dead)
        s.dead_t0 = [d[0] for d in s.dead]
        # holder estimate: who has the ball, from the catches
        hs = sorted([(it['t'], it['pid']) for it in S.ball if it['kind'] == 'hold'])
        s.hold_t = [h[0] for h in hs]
        s.hold_p = [h[1] for h in hs]
        rel = sorted([it['t'] - (0.6 if it['kind'] == 'pass' else 0.4) for it in S.ball if it['kind'] in ('pass', 'shot', 'steal', 'toss', 'oob', 'tip')])
        s.rel_t = rel
        s.noise = {}

    def in_dead(s, t):
        import bisect
        i = bisect.bisect_right(s.dead_t0, t) - 1
        return i >= 0 and s.dead[i][0] <= t <= s.dead[i][1]

    def holder(s, t):
        import bisect
        i = bisect.bisect_right(s.hold_t, t) - 1
        if i < 0:
            return None, 0.0
        t_catch = s.hold_t[i]
        j = bisect.bisect_right(s.rel_t, t) - 1
        if j >= 0 and s.rel_t[j] > t_catch:
            return None, 0.0
        return s.hold_p[i], t - t_catch

    def noise_of(s, pid, t):
        if pid not in s.noise:
            r = random.Random(pid)
            s.noise[pid] = [(r.uniform(0.55, 0.85), r.uniform(0, 6.3), r.uniform(0.3, 0.5), r.uniform(0, 6.3)) for _ in range(2)]
        out = []
        for w1, p1, w2, p2 in s.noise[pid]:
            out.append(1.4 * math.sin(w1 * t + p1) + 0.8 * math.sin(w2 * t + p2))
        return np.array(out)

    def window(s, t):
        import bisect
        i = bisect.bisect_right(s.poss_t0, t) - 1
        return s.poss[i] if i >= 0 else None

    def targets(s, t, on, P):
        """Target point and top speed for every player on the floor at time t."""
        S = s.S
        tg, vmax = {}, {}
        W = s.window(t)
        dead = s.in_dead(t)
        hold_pid, held = s.holder(t)
        ball_xy = P[hold_pid] if hold_pid in P else None
        if W:
            b = W['b']
            hoop = HOOPS[b]
            slot = dict(W['slot'])
            for ts, x1, x2 in W['swaps']:
                if ts <= t and x1 in slot and x2 in slot:
                    slot[x1], slot[x2] = slot[x2], slot[x1]
            sh = W['shot']
            for pid in W['off']:
                if pid not in on:
                    continue
                u, v = slot[pid]
                pt = S.W(b, u, v) + s.noise_of(pid, t)
                if pid == hold_pid and held > 1.4 and not dead:
                    pt = pt + unit(hoop - pt) * min(7.0, (held - 1.4) * 5.0)
                if sh and sh['pid'] != pid and sh['t'] - 2.5 <= t <= sh['t'] + 0.3:
                    d = pt - sh['L']
                    if np.hypot(*d) < 8:
                        pt = sh['L'] + unit(d) * 9.0
                tg[pid] = pt
            for d_ in W['defn']:
                if d_ not in on:
                    continue
                o = W['match'].get(d_)
                if o not in P:
                    tg[d_] = P[d_]
                    continue
                op = P[o]
                to_h = hoop - op
                dist = np.hypot(*to_h)
                if o == hold_pid:
                    g = op + unit(to_h) * 3.2
                else:
                    g = op + unit(to_h) * min(7.0, max(3.5, 0.25 * dist))
                    if ball_xy is not None and np.hypot(*(op - ball_xy)) > 18:
                        g = g + (hoop + unit(ball_xy - hoop) * 9.0 - g) * 0.35
                dg = g - hoop
                if np.hypot(*dg) > 40:
                    g = hoop + unit(dg) * 40
                tg[d_] = g
        for pid in on:
            vm = 10.0 if dead else (17.0 if pid == hold_pid else 22.0)
            best = None
            lst = s.ovr_by_pid.get(pid)
            if lst:
                k = s.ovr_ptr[pid]
                act = s.ovr_act[pid]
                while k < len(lst) and lst[k]['t0'] <= t:
                    act.append(lst[k])
                    k += 1
                s.ovr_ptr[pid] = k
                act[:] = [o for o in act if o['t1'] >= t]
                for o in act:
                    if best is None or o['prio'] >= best['prio']:
                        best = o
            if best:
                if best['kind'] == 'stand':
                    if 'hold_pt' not in best or best.get('hold_for') != id(best):
                        best['hold_pt'] = P[pid].copy()
                        best['hold_for'] = id(best)
                    tg[pid] = best['hold_pt']
                elif best['fn'] is not None:
                    f = best['fn']
                    if f[0] == 'ring':
                        hb = HOOPS[f[1]]
                        dv = unit(P[pid] - hb)
                        if (f[1] == 0 and dv[0] < 0.2) or (f[1] == 1 and dv[0] > -0.2):
                            dv = unit(np.array([0.5 if f[1] == 0 else -0.5, dv[1] if abs(dv[1]) > 0.1 else 0.8]))
                        tg[pid] = hb + dv * f[2]
                    elif f[0] == 'box':
                        # box out: between his man and the rim, 5 to 11 ft out
                        hb = HOOPS[f[1]]
                        o = W['match'].get(pid) if W and pid in W['match'] else None
                        if o is None and W:
                            o = next((d_ for d_, oo in W['match'].items() if oo == pid), None)
                        ref = P[o] if o in P else P[pid]
                        dv = ref - hb
                        r = min(11.0, max(5.0, 0.55 * np.hypot(*dv)))
                        tg[pid] = hb + unit(dv) * r
                    elif f[0] == 'contest' and f[1] in P:
                        sp = P[f[1]]
                        tg[pid] = sp + unit(HOOPS[f[2]] - sp) * 2.2
                    elif f[0] == 'jump' and f[1] in P:
                        tg[pid] = P[f[1]] + unit(P[pid] - P[f[1]]) * 1.5
                else:
                    tg[pid] = best['pt']
                if best['vmax']:
                    vm = best['vmax']
                elif best['kind'] in ('shooter', 'rebounder', 'contest', 'boxout', 'crash', 'receiver'):
                    vm = 22.0 if not dead else 12.0
            if pid not in tg:
                tg[pid] = P[pid]
            vmax[pid] = vm
        return tg, vmax

    def run(s):
        S = s.S
        n = s.n
        slots = list(S.st[1][S.home]) + list(S.st[1][S.away])
        pos = np.zeros((n, 10, 2))
        pids = np.zeros((n, 10), dtype=np.int64)
        P, V = {}, {}
        # starting spots: the tip-off circle
        for k, pid in enumerate(slots):
            P[pid] = np.array([47.0 + (k % 5 - 2) * 6.0 * (1 if k < 5 else -1), 25.0 + (6 if k < 5 else -6)])
            V[pid] = np.zeros(2)
        tg0, _ = s.targets(0.0, set(slots), P)
        for pid in slots:
            P[pid] = np.array(tg0[pid], float)
        subs = sorted(S.subs, key=lambda x: x['t0'])
        si = 0
        pending = []
        period_starts = {p: T0 for p, T0, T1 in S.periods}
        for f in range(n):
            t = f * DT
            while si < len(subs) and subs[si]['t0'] <= t:
                pending.append(subs[si])
                si += 1
            for sb in list(pending):
                if sb['out'] not in slots:
                    pending.remove(sb)
                    continue
                near = np.hypot(*(P[sb['out']] - TABLE)) < 4.0
                if near or t >= sb['deadline']:
                    k = slots.index(sb['out'])
                    slots[k] = sb['inn']
                    P[sb['inn']] = P[sb['out']].copy()
                    V[sb['inn']] = np.zeros(2)
                    pending.remove(sb)
            # a new period starts with its own fives (substitutions between periods)
            for p, T0 in period_starts.items():
                if abs(t - T0) < DT / 2 and p > 1:
                    want = S.st[p][S.home] + S.st[p][S.away]
                    for k in range(10):
                        if slots[k] not in want:
                            new = [x for x in want if x not in slots]
                            team_k = S.home if k < 5 else S.away
                            new = [x for x in new if S.team_of.get(x) == team_k]
                            if new:
                                P[new[0]] = P[slots[k]].copy()
                                V[new[0]] = np.zeros(2)
                                slots[k] = new[0]
            on = set(slots)
            tg, vmax = s.targets(t, on, P)
            for pid in slots:
                d = tg[pid] - P[pid]
                dist = np.hypot(*d)
                vd = np.zeros(2) if dist < 0.5 else d * 1.9
                sp = np.hypot(*vd)
                if sp > vmax[pid]:
                    vd *= vmax[pid] / sp
                # keep bodies apart
                for q in slots:
                    if q == pid:
                        continue
                    dq = P[pid] - P[q]
                    r = np.hypot(*dq)
                    if r < 2.3:
                        vd += unit(dq) * (2.3 - r) * 6.0
                dv = vd - V[pid]
                acc = 16.0 if np.dot(dv, V[pid]) >= 0 else 22.0
                m = np.hypot(*dv)
                if m > acc * DT:
                    dv *= acc * DT / m
                V[pid] = V[pid] + dv
                P[pid] = P[pid] + V[pid] * DT
            for k, pid in enumerate(slots):
                pos[f, k] = P[pid]
                pids[f, k] = pid
        s.pos, s.pids = pos, pids
        s.where = [dict(zip(row.tolist(), range(10))) for row in pids]
        return pos, pids

    def correct_shooters(s):
        """Put each shooter exactly on his spot at the release, easing in over 1.2 s before and
        out over 0.8 s after."""
        S = s.S
        res = []
        for sh in S.shots:
            fr = int(round(sh['t'] * FPS))
            if fr >= s.n:
                continue
            ks = np.where(s.pids[fr] == sh['pid'])[0]
            if not len(ks):
                res.append(None)
                continue
            k = ks[0]
            r = sh['L'] - s.pos[fr, k]
            res.append(float(np.hypot(*r)))
            for f in range(max(0, fr - 30), min(s.n, fr + 21)):
                if s.pids[f, k] != sh['pid']:
                    continue
                t = f * DT
                w = smoothstep(sh['t'] - 1.2, sh['t'], t) if t <= sh['t'] else 1 - smoothstep(sh['t'], sh['t'] + 0.8, t)
                s.pos[f, k] += r * w
        return res

    def P_at(s, pid, t):
        f = min(s.n - 1, max(0, int(round(t * FPS))))
        k = s.where[f].get(pid)
        return None if k is None else s.pos[f, k]

    def V_at(s, pid, t):
        a, b = s.P_at(pid, t - 0.12), s.P_at(pid, t + 0.12)
        if a is None or b is None:
            return np.zeros(2)
        return (b - a) / 0.24


# --- the ball ----------------------------------------------------------------------------------
class Ball:
    def __init__(s, S, sim):
        s.S, s.sim = S, sim
        s.items = sorted(S.ball, key=lambda it: (it['t'], 0 if it['kind'] in ('pass', 'toss', 'steal', 'oob', 'tip', 'shot', 'rest_end') else 1))

    def fwd(s, pid, t, team):
        v = s.sim.V_at(pid, t)
        p = s.sim.P_at(pid, t)
        b = s.S.basket(team, s.period_at(t)) if team else 0
        to_hoop = unit(HOOPS[b] - p) if p is not None else np.array([1.0, 0])
        w = smoothstep(2.0, 7.0, float(np.hypot(*v)))
        return unit(to_hoop * (1 - w) + unit(v) * w)

    def period_at(s, t):
        for p, T0, T1 in s.S.periods:
            if T0 - 1e-6 <= t <= T1 + 1e-6:
                return p
        return s.S.periods[-1][0]

    def hand(s, pid, t, team, z=4.2):
        p = s.sim.P_at(pid, t)
        if p is None:
            return None
        f = s.fwd(pid, t, team)
        return np.array([*(p + f * 0.85), z])

    def resolve(s):
        """Start time of each item (a pass leaves the hands before it is caught)."""
        items = s.items
        for i, it in enumerate(items):
            it['start'] = it['t']
            if it['kind'] == 'pass':
                prev_hold = next((x for x in reversed(items[:i]) if x['kind'] == 'hold'), None)
                frm = prev_hold['pid'] if prev_hold else None
                it['frm'] = frm
                a = s.hand(frm, it['t'] - 0.5, it['team']) if frm else None
                b = s.hand(it['to'], it['t'], it['team'])
                d = np.hypot(*(a[:2] - b[:2])) if a is not None and b is not None else 15
                dur = min(1.2, max(0.3, d / 38.0))
                if prev_hold:
                    dur = min(dur, max(0.15, it['t'] - prev_hold['t'] - 0.3))
                it['start'] = it['t'] - dur
                it['bounce'] = rng.random() < 0.12 and d > 12
            elif it['kind'] == 'shot':
                it['start'] = it['t'] - 0.38
            elif it['kind'] == 'toss':
                it['start'] = it['t'] - it['dur']
                it['resize'] = True
            elif it['kind'] == 'tip':
                it['start'] = it['t']
        items.sort(key=lambda it: it['start'])
        # a toss over a long way (the ball sent back up the floor) takes longer, starting earlier,
        # but never before whatever came before it
        for i, it in enumerate(items):
            if not it.get('resize') or i == 0:
                continue
            p0 = s.eval(i - 1, it['start'])
            p1 = s.hand(it['pid'], it['t'], it['team'])
            if p1 is None:
                continue
            d = float(np.hypot(*(p1[:2] - p0[:2])))
            want = min(2.2, max(it['dur'], d / 28.0))
            it['start'] = max(items[i - 1]['start'] + 0.15, it['t'] - want)
            it['dur'] = it['t'] - it['start']
            it.pop('p0', None)
        items.sort(key=lambda it: it['start'])

    def run(s):
        s.resolve()
        n = s.sim.n
        out = np.zeros((n, 3))
        items = s.items
        starts = [it['start'] for it in items]
        import bisect
        s.cache = {}
        for f in range(n):
            t = f * DT
            i = bisect.bisect_right(starts, t) - 1
            if i < 0:
                out[f] = [47.0, 25.0, 0.4]
                continue
            out[f] = s.eval(i, t)
        out[:, 2] = np.maximum(out[:, 2], 0.4)
        s.out = out
        return out

    def eval(s, i, t):
        it = s.items[i]
        nxt = s.items[i + 1] if i + 1 < len(s.items) else None
        t_next = nxt['start'] if nxt else 1e9
        k = it['kind']
        if k == 'hold':
            return s.eval_hold(it, t, t_next)
        if k == 'pass':
            return s.eval_pass(it, t)
        if k == 'shot':
            return s.eval_shot(it, t, nxt, t_next)
        if k == 'toss':
            if 'p0' not in it:
                it['p0'] = s.eval(i - 1, it['start']) if i > 0 else np.array([47.0, 25.0, 4.0])
            p1 = s.hand(it['pid'], it['t'], it['team'])
            return s.arc(it['p0'], p1 if p1 is not None else it['p0'], it['start'], it['t'], t, g=20.0)
        if k == 'steal':
            a = s.hand(it['frm'], it['t'], s.S.team_of.get(it['frm']), 3.6)
            b = s.hand(it['to'], it['t'] + 0.35, it['team'], 3.6)
            if t <= it['t'] + 0.35 and a is not None and b is not None:
                return s.arc(a, b, it['t'], it['t'] + 0.35, t, g=20.0)
            return b if b is not None else np.array([47.0, 25.0, 3.0])
        if k == 'oob':
            if 'p0' not in it:
                it['p0'] = s.eval(i - 1, it['start']) if i > 0 else s.hand(it['frm'], it['t'], it['team'])
                if it['p0'] is None:
                    it['p0'] = np.array([47.0, 25.0, 4.0])
                x, y = it['p0'][:2]
                tgt = np.array([x + rng.uniform(-4, 4), -3.5 if y < 25 else 53.5, 0.4])
                it['p1'] = tgt
            return s.chain(it['p0'], it['p1'], it['t'], it['t'] + 0.9, t, 1)
        if k == 'tip':
            c0 = np.array([47.0, 25.0, 5.5])
            top = np.array([47.0, 25.0, 11.2])
            if t <= it['t_tip']:
                return s.arc(c0, top, it['start'], it['t_tip'], t, g=G)
            p1 = s.hand(it['pid'], it['t_tip'] + 0.8, it['team'], 5.0)
            return s.arc(top, p1, it['t_tip'], it['t_tip'] + 0.8, t, g=20.0)
        if k == 'rest_end':
            if 'p0' not in it:
                it['p0'] = s.eval(i - 1, it['start']) if i > 0 else np.array([47.0, 25.0, 0.4])
            return it['p0']
        return np.array([47.0, 25.0, 0.4])

    @staticmethod
    def arc(p0, p1, t0, t1, t, g=G):
        D = max(1e-3, t1 - t0)
        u = min(max((t - t0) / D, 0.0), 1.0)
        tt = u * D
        xy = p0[:2] + (p1[:2] - p0[:2]) * u
        vz = (p1[2] - p0[2] + 0.5 * g * D * D) / D
        z = p0[2] + vz * tt - 0.5 * g * tt * tt
        return np.array([xy[0], xy[1], z])

    def chain(s, p0, p1, t0, t1, t, nb):
        """From p0 to p1 with nb bounces on the floor between."""
        if nb <= 0:
            return s.arc(p0, p1, t0, t1, t)
        pts = [p0]
        for k in range(1, nb + 1):
            q = p0 + (p1 - p0) * (k / (nb + 1.0))
            pts.append(np.array([q[0], q[1], 0.4]))
        pts.append(p1)
        # later hops are shorter
        w = np.array([1.0] + [0.8 ** k for k in range(1, nb + 1)])
        w = w / w.sum()
        ts = [t0]
        for k in range(nb + 1):
            ts.append(ts[-1] + (t1 - t0) * w[k])
        for k in range(nb + 1):
            if t <= ts[k + 1] or k == nb:
                return s.arc(pts[k], pts[k + 1], ts[k], ts[k + 1], t)

    def eval_hold(s, it, t, t_next):
        pid, team = it['pid'], it['team']
        p = s.sim.P_at(pid, t)
        if p is None:
            return np.array([47.0, 25.0, 3.0])
        f = s.fwd(pid, t, team)
        right = np.array([f[1], -f[0]])
        held = t - it['t']
        left = t_next - t
        style = it['style']
        dribble = False
        if style == 'auto':
            dribble = held > 0.45 and left > 0.35 and (t_next - it['t']) > 1.3
        elif style == 'ft':
            dribble = 0.3 < held < 1.9 and left > 0.5
        if dribble:
            ph = ((held - 0.45) / 0.5) % 1.0
            z = 0.45 + 2.85 * abs(math.sin(math.pi * (ph + 0.5)))
            xy = p + right * 1.05 + f * 0.45
            return np.array([xy[0], xy[1], z])
        xy = p + f * 0.85
        return np.array([xy[0], xy[1], 4.0])

    def eval_pass(s, it, t):
        a = s.hand(it['frm'], it['start'], it['team']) if it.get('frm') else None
        b = s.hand(it['to'], it['t'], it['team'])
        if a is None:
            a = b
        if b is None:
            return a
        if it.get('bounce'):
            return s.chain(a, b, it['start'], it['t'], t, 1)
        return s.arc(a, b, it['start'], it['t'], t, g=20.0)

    def eval_shot(s, it, t, nxt, t_next):
        S = s.S
        pid, b = it['pid'], it['b']
        hoop = HOOPS[b]
        kind = it['shot_kind']
        hgt = {'jump': 8.9, 'layup': 9.4, 'dunk': 10.4, 'ft': 7.6, 'heave': 8.3}[kind]
        if 'p_rel' not in it:
            p = s.sim.P_at(pid, it['t'])
            p = p if p is not None else it['L']
            xy = p + unit(hoop - p) * 0.6
            it['p_rel'] = np.array([xy[0], xy[1], hgt])
            it['t_rim'] = it['t'] + it['fl']
            if it['made']:
                it['rim'] = np.array([hoop[0], hoop[1], 9.45])
            else:
                ang = math.atan2(*(it['p_rel'][:2] - hoop)[::-1]) + rng.uniform(-1.0, 1.0)
                it['rim'] = np.array([hoop[0] + 0.8 * math.cos(ang), hoop[1] + 0.8 * math.sin(ang), 10.1])
            if it['blk']:
                it['blk_pt'] = it['p_rel'] + np.array([*(unit(hoop - it['p_rel'][:2]) * 2.0), 0.9])
                it['t_rim'] = it['t'] + 0.14
                it['rim'] = it['blk_pt']
        tr = it['t']
        if t <= tr:
            # the gather: up from the hands to the release
            p = s.sim.P_at(pid, t)
            p = p if p is not None else it['L']
            xy = p + unit(hoop - p) * 0.6
            u = smoothstep(tr - 0.38, tr, t)
            return np.array([xy[0], xy[1], 4.0 + (hgt - 4.0) * u])
        if t <= it['t_rim']:
            return s.arc(it['p_rel'], it['rim'], tr, it['t_rim'], t, g=G)
        tau = t - it['t_rim']
        if it['made']:
            # through the net and down, then two hops toward the baseline
            Dd = 0.586
            if tau < Dd:
                z = 9.45 - 6.0 * tau - 0.5 * G * tau * tau
                return np.array([hoop[0], hoop[1], max(0.4, z)])
            p0 = np.array([hoop[0], hoop[1], 0.4])
            mid = np.array([hoop[0] + (-1.6 if b == 0 else 1.6), hoop[1] + 0.6, 0.4])
            base = np.array([hoop[0] + (-2.6 if b == 0 else 2.6), hoop[1] + 1.0, 0.4])
            t1 = it['t_rim'] + Dd
            if t < t1 + 0.75:
                return s.arc(p0, mid, t1, t1 + 0.75, t)
            if t < t1 + 1.2:
                return s.arc(mid, base, t1 + 0.75, t1 + 1.2, t)
            return base
        # a miss: off the rim to whoever rebounds, or out of bounds
        if nxt is not None and nxt['kind'] == 'hold' and nxt.get('reb'):
            R = nxt['pid']
            pr = s.sim.P_at(R, nxt['t'])
            zc = 7.3 if pr is not None and np.hypot(*(pr - hoop)) < 15 else 4.5
            p1 = s.hand(R, nxt['t'], nxt['team'], zc)
            if p1 is None:
                p1 = np.array([hoop[0], hoop[1], 0.4])
            D = nxt['t'] - it['t_rim']
            nb = 0 if D < 1.15 else 1 if D < 2.3 else 2
            return s.chain(it['rim'], p1, it['t_rim'], nxt['t'], t, nb)
        if 'oob' not in it:
            side = -3.5 if rng.random() < 0.5 else 53.5
            it['oob'] = np.array([hoop[0] + (6 if b == 0 else -6), side, 0.4])
        return s.chain(it['rim'], it['oob'], it['t_rim'], it['t_rim'] + 1.6, t, 2)


# --- output ------------------------------------------------------------------------------------
def clock_at(S, n):
    gc = np.zeros(n)
    q = np.zeros(n, dtype=np.int64)
    by_p = {}
    for T, p, c in S.anchors:
        by_p.setdefault(p, []).append((T, c))
    for p, T0, T1 in S.periods:
        an = sorted(by_p[p])
        ts = np.array([a[0] for a in an])
        cs = np.array([a[1] for a in an])
        f0, f1 = int(round(T0 * FPS)), min(n - 1, int(round(T1 * FPS)))
        tt = np.arange(f0, f1 + 1) * DT
        gc[f0:f1 + 1] = np.interp(tt, ts, cs)
        q[f0:f1 + 1] = p
    # never run backwards
    return gc, q


def shot_clock(S, gc, q, n):
    sc = np.full(n, 65535, dtype=np.int64)
    ev = sorted(S.sc_events)
    dead = sorted(S.dead)
    import bisect
    starts = [d[0] for d in dead]
    val, ei = 24.0, 0
    on = False
    for f in range(n):
        t = f * DT
        while ei < len(ev) and ev[ei][0] <= t:
            _, kind, _ = ev[ei]
            val = 24.0 if kind == 'new' else max(val, 14.0)
            on = True
            ei += 1
        i = bisect.bisect_right(starts, t) - 1
        dead_now = i >= 0 and dead[i][0] <= t <= dead[i][1]
        if on and not dead_now and f > 0 and q[f] == q[f - 1]:
            val = max(0.0, val - max(0.0, gc[f - 1] - gc[f]))
        if f > 0 and q[f] != q[f - 1]:
            on = False
        sc[f] = int(round(val * 10)) if on and val <= gc[f] + 1e-6 else 65535
    for t0, t1 in S.ft_spells:
        sc[int(t0 * FPS):int(t1 * FPS) + 1] = 65535
    return sc


def write(S, sim, ballpos, out_dir, gid, date):
    n = sim.n
    gc, q = clock_at(S, n)
    sc = shot_clock(S, gc, q, n)
    everyone = sorted(set(int(x) for x in np.unique(sim.pids)) | set(p for sh in S.shots for p in [sh['pid']]))
    everyone = [p for p in everyone if p in S.info]
    everyone.sort(key=lambda p: (0 if S.team_of[p] == S.home else 1, S.info[p]['last']))
    idx = {p: i for i, p in enumerate(everyone)}
    roster = [dict(id=p, first=S.info[p]['first'], last=S.info[p]['last'], jersey=str(S.info[p]['jersey']),
                   pos=S.info[p]['pos'], team=0 if S.team_of[p] == S.home else 1) for p in everyone]
    pid_arr = np.vectorize(lambda p: idx.get(int(p), 255))(sim.pids).astype(np.uint8)
    buf = bytearray(struct.pack('<I', n))
    buf += np.round(ballpos * 100).astype('<i2').tobytes()
    buf += np.round(sim.pos * 100).reshape(n, 20).astype('<i2').tobytes()
    buf += np.round(gc * 10).astype('<u2').tobytes()
    buf += sc.astype('<u2').tobytes()
    buf += pid_arr.reshape(n * 10).tobytes()
    buf += q.astype(np.uint8).tobytes()
    z = gzip.compress(bytes(buf), 9, mtime=0)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'frames.gz.txt'), 'w') as fh:
        fh.write(base64.b64encode(z).decode())
    # shots for the timeline and the shot animation: the frame where the ball first passes 6.5 ft
    shots = []
    for sh in sorted(S.shots, key=lambda x: x['t']):
        f0 = int(round((sh['t'] - 0.5) * FPS))
        f1 = int(round(sh['t'] * FPS)) + 1
        fr = next((f for f in range(max(0, f0), min(n, f1 + 1)) if ballpos[f, 2] >= 6.5), None)
        if fr is None or sh['pid'] not in idx:
            continue
        shots.append(dict(f=fr, shooter=idx[sh['pid']], dist=round(sh['d'], 1), q=int(q[fr]), clock=int(round(gc[fr] * 10))))
    qs = {}
    for p, T0, T1 in S.periods:
        qs[str(p)] = int(round(T0 * FPS))
    names = {'GSW': 'Golden State Warriors', 'CLE': 'Cleveland Cavaliers'}
    meta = dict(gameid=gid, date=date, fps=FPS, frames=n,
                home=dict(name=names.get(S.home, S.home), abbr=S.home),
                visitor=dict(name=names.get(S.away, S.away), abbr=S.away),
                roster=roster, shots=shots, quarterStart=qs, reconstructed=True,
                bytes=len(base64.b64encode(z)))
    with open(os.path.join(out_dir, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, ensure_ascii=False, separators=(',', ':'))
    return meta


def main():
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    pbp, gid, roster_path, out_dir = sys.argv[1:5]
    acts, home, away = load_actions(pbp, gid)
    info = {int(k): v for k, v in json.load(open(roster_path)).items() if k.isdigit()}
    team_of = team_of_players(acts)
    for pid in list(team_of):
        if pid not in info:
            # a coach's technical, say: someone who never takes the floor
            if any(a['pid'] == pid and a['type'] not in ('foul', 'freethrow') for a in acts):
                raise SystemExit(f'no roster entry for {pid}')
            print(f'note: {pid} is not in the roster and never plays; left out')
            del team_of[pid]
    st = starters(acts, team_of, [home, away])
    S = Script(acts, home, away, team_of, info, st)
    S.build()
    sim = Sim(S)
    sim.run()
    res = sim.correct_shooters()
    ball = Ball(S, sim)
    bp = ball.run()
    meta = write(S, sim, bp, out_dir, gid, json.load(open(roster_path)).get('_date', ''))
    # checks
    r = [x for x in res if x is not None]
    sp = np.hypot(*np.diff(sim.pos, axis=0).transpose(2, 0, 1)) * FPS
    print(f'{home} vs {away}: {sim.n} frames ({sim.n / FPS / 60:.1f} min), {len(meta["shots"])} shots in meta '
          f'of {len(S.shots)}, {len(S.subs)} substitutions')
    print(f'shooter off his spot at the release before correction: median {np.median(r):.1f} ft, '
          f'90% {np.percentile(r, 90):.1f}, max {max(r):.1f}')
    print(f'player speed: 99% {np.percentile(sp, 99):.1f} ft/s, max {sp.max():.1f}')


if __name__ == '__main__':
    main()
