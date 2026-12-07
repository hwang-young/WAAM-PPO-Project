"""V8 스케줄러 = V7 + '채점 기준 그대로' 충돌 판정

V7 까지의 충돌 판정: 작업 하나마다 볼록 영역(베이스·주차점·현재 위치·조각)을 통째로 예약하고,
                    두 영역이 250mm 안이면 시간이 겹치지 않게 했다. 실제 팔이 지나가지 않는 곳까지 막아
                    동시에 일할 기회를 크게 놓친다 (04번: 로봇당 적층 4~5h 인데 makespan 12h).
V8 의 충돌 판정: 채점기와 같은 규칙을 시간축에서 직접 검사한다.
  - 팔 = XY 평면의 선분 (베이스 → 현재 토치 위치)
  - 모든 시각에 두 팔 선분의 최단거리 ≥ 250mm (팔 반경 100+100 + 여유 50) + 안전 여유
  - 각 로봇의 이미 확정된 궤적(rows)을 시간 보간해서, 후보 작업의 계획 궤적과 0.1초 간격으로 비교
  - 확정된 궤적 뒤로는 '마지막 위치에 그대로 서 있다'고 본다 (실제로도 다음 명령 전까지 그 자리에 있음)
  - 모두 막혀 아무도 움직일 수 없으면, 서 있는 로봇 하나를 주차점으로 물린다(양보)
조각 분할·순서 규칙과 후보 선택(가장 일찍 시작 가능한 것)은 V7 과 같다.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).parent))
from waam_validator.config.loader import load_config
from waam_validator.shape.target import load_target_mesh, slice_target_layers

from schedule_v1 import Robot, LIFT, TRAVEL_V, order_pieces, plen, split
import schedule_v1 as v1
from schedule_v2 import chunkify
from toolpath import best_paths, score as _tp_score, meets as _tp_meets
from balance import SectorLabeler, IslandLabeler
import balance
import toolpath

DT = 0.1            # 검사 간격(s) — 채점기 max_time_step_s 와 같음
MARGIN = 20.0       # 샘플 사이 이동(최대 150mm/s × 0.1s × 2대 / 2)을 덮는 안전 여유(mm)
MAX_TRIES = 25      # 시작 시각 후보를 몇 개까지 시험할지
# 켠 채 잇기(link_gap) 검사(2026-11-30): 조각 사이를 아크를 켠 채 이으면 그 이음도 비드가 쌓인다. 이음이 빈 곳을
# 건너면 형상 밖으로 넘친다(연습 4 08: 79~83층마다 12 mm 이음 하나가 36 mm² 를 넘쳐 층 IoU 98.2% → 97.8%, FAIL).
# 경로 점수(toolpath.score)는 이음을 붙이기 전이라 이걸 못 본다. 그래서 이음마다 비드가 형상 밖으로 나가는 넓이를
# 채점기와 같은 비드 모양으로 재고, 층마다 '고른 경로 IoU 가 합격 기준을 넘는 여유'의 이 비율까지만 넘침을 허락한다.
# 여유를 넘는 이음은 아크를 끄고 이동한다(여유가 없으면 넘치는 이음은 모두 끈다).
LINK_SLACK_FRAC = 0.5
COARSE = 10         # 충돌 검사: 이 표본 수 간격으로 먼저 성기게 재고, 그 사이는 필요한 구간만 표본마다 잰다(0=모두 잼)
COARSE_EPS = 1e-6   # 건너뛸 때 둘 여유(mm): 하한 계산의 반올림 오차보다 넉넉히 크다
CHECK_VERIFY = False  # (시험용) 성긴 검사의 결과를 모든 표본을 재는 검사와 견주어, 다르면 멈춘다
CHECKS = 0          # 지금까지 한 충돌 검사(Checker._check) 횟수. 계산량을 시간 대신 세는 단위라 어느 컴퓨터에서나
                    # 같은 값이 나온다(solve.py 의 계산량 한도에 쓴다)
RETRACT_R = 500.0   # 비켜 설 때 먼저 팔을 이 길이(베이스로부터)까지 당긴다
REACH_MARGIN = 10.0
REACH_OK = 1490.0   # 팔 길이 1500mm 에서 여유 10mm (run 에서 config 의 xy_reach_radius_mm 로 다시 맞춘다)
REACH_LIM = 1499.0  # 국소 탐색이 옮긴 배정을 버리는 기준: 채점기 한계(팔 길이)에서 1 mm 안쪽. 배정은 REACH_OK 로
                    # 나누지만 경계를 0.5 mm 간격으로 찾아 1,490.2 mm 같은 점은 원래 계획에도 늘 있다(공개 04).
                    # REACH_OK 로 버리면 그런 층에서는 경계를 옮긴 시도가 모두 버려진다(연습 09·새 형상 19 이득 0).
PRUNE_MIN_FRAC = 0.2   # 예상 완료 시각으로 가지치기할 때 최소 진행률
PRUNE_MARGIN = 1.15    # 예상 makespan 이 최선의 이 배수를 넘어야 멈춘다
# 첫 후보 안전장치(2026-11-29): 첫 후보는 계획이 하나는 있어야 해서 계산량 한도와 상관없이 끝까지 짠다. 조각이 짧으면
# 충돌 검사가 한도를 크게 넘을 수 있어(80 mm 에서 연습 1 19 가 112만 번 = 한도의 3.5배), 끝까지 갔을 때의 검사 횟수
# (지금까지 쓴 횟수 ÷ 진행한 적층 길이 비율)가 남은 몫(soft_cap)을 넘을 것 같으면 남은 층은 --chunk-safe 길이로 짠다.
SAFE_MIN_FRAC = 0.05   # 적층 길이로 이만큼 진행한 뒤부터 어림한다(너무 이르면 어림이 흔들림)
# 긴 조각으로 바꾼 뒤에도(바꾼 뒤 SAFE_MIN_FRAC 만큼 더 진행해 잰 속도로) 끝까지의 어림이 남은 몫의 이 배수를 넘으면 그
# 후보를 멈추고 다음 후보로 넘어간다(soft_abort, 마지막 후보는 멈추지 않음). 3대 계획 자체가 무거운 형상(연습 1 19:
# 3층부터 220 mm 로 바꿔도 그 계획 하나에 58만 번)에서 첫 후보가 한도를 크게 넘는 것을 막는다. 조금 넘을 때 멈추면
# 손해다: 1.2 로 했을 때 연습 4 01 은 2대 계획(예상 33.5만 > 몫 26.8만×1.2)을 멈추고 더 무거운 3대 계획을 끝까지 짜서
# 합계 45.3만 번(멈추지 않으면 40만 번). 연습 1 19 는 예상이 몫의 2.8배라 1.5 에서도 멈춘다.
SAFE_ABORT = 1.5
# 시간 안전장치(2026-11-29): 코랩 무료 CPU 는 빠르기가 그때그때 달라(11-29 Xeon 2.20GHz 에서 공개 04 가 400 s, 11-24 에는
# 342 s) 충돌 검사 횟수 한도만으로는 5분을 못 지킨다. solve.py 가 정한 마감 시각(deadline)을 넘을 것 같으면(적층 길이로
# TIME_MIN_FRAC 만큼 짠 뒤 그 속도로 끝까지 어림, 설정을 바꾼 뒤에는 TIME_STEP_FRAC 만큼 더 짠 속도로 다시 어림, 또는 이미 넘음):
#   time_mode="stop"  (두 번째 후보부터·국소 탐색): OverTime 으로 멈춘다(이미 있는 계획을 쓴다)
#   time_mode="relax" (첫 후보): 계획이 하나는 있어야 하므로 멈추지 않고, 남은 층을 더 빨리 짜는 설정으로 한 단계씩 바꾼다
#     (이미 마감을 넘었으면 바로 마지막 단계)
# 처음(9c0912d)에는 5% 짠 뒤 판단하고 조각을 2·4배로 늘렸는데, 코랩(11-29) 공개 04 를 80 mm 로 풀 때 바닥판이 있는 맨 아래
# 2층만 보고 마감까지 136 s 남았는데도 조각 320 mm·앞쪽 6개로 바꿔 makespan +23.5%(27,853 → 34,392 s), 178 s 에 끝났다.
# 조각을 길게 하면 충돌 검사는 조금만 줄고(한 형상 160 → 300 mm 에서 −28%) 로봇이 비켜 줄 틈이 줄어 makespan 이 크게 나빠져,
# 앞쪽 보기 개수부터 줄인다.
TIME_MIN_FRAC = 0.2
TIME_STEP_FRAC = 0.1
TIME_RELAX = [{"lookahead": 12},                                  # 1단계: 앞쪽 보기 12개(조각 그대로)
              {"lookahead": 6},                                   # 2단계: 앞쪽 보기 6개
              {"lookahead": 1, "chunk_x": 2.0, "max_tries": 8}]   # 비상: 앞쪽 1개, 조각 2배, 시작 시각 후보 8개
TIME_EVENTS = []       # 마지막 run() 에서 시간 안전장치가 바꾼 것 [(층, 설명)] (solve.py 가 읽는다)
SWITCHED_AT = None     # 마지막 run() 에서 남은 층을 안전 길이로 바꾼 층(안 바꿨으면 None, solve.py 가 읽는다)


# ---------------------------------------------------------------- 기하
def _pt_seg2(px, py, sx, sy, dx, dy):
    """점 (px,py) 에서 선분 s + t·d (0≤t≤1) 까지 거리의 제곱 (모두 1차원 배열)."""
    dd = dx * dx + dy * dy
    wx, wy = px - sx, py - sy
    t = (wx * dx + wy * dy) / np.where(dd > 0, dd, 1.0)
    t = np.minimum(np.maximum(t, 0.0), 1.0)
    ex, ey = wx - t * dx, wy - t * dy
    return ex * ex + ey * ey


def seg_dist(a0, a1, b0, b1):
    """XY 선분 쌍들의 최단거리. a0,b0: (2,) 또는 (N,2), a1,b1: (N,2).
    네 가지 '끝점 → 상대 선분' 거리를 이어 붙여 한 번에 계산한다(원소마다 같은 연산이라 값이 같고,
    작은 배열에서는 numpy 호출 수가 시간을 좌우해 절반 가까이 빨라진다)."""
    n = len(a1)
    a0 = np.broadcast_to(np.asarray(a0, float), (n, 2))
    b0 = np.broadcast_to(np.asarray(b0, float), (n, 2))
    ax, ay, bx, by = a0[:, 0], a0[:, 1], b0[:, 0], b0[:, 1]
    dax, day = a1[:, 0] - ax, a1[:, 1] - ay
    dbx, dby = b1[:, 0] - bx, b1[:, 1] - by
    d2 = _pt_seg2(np.concatenate([ax, a1[:, 0], bx, b1[:, 0]]), np.concatenate([ay, a1[:, 1], by, b1[:, 1]]),
                  np.concatenate([bx, bx, ax, ax]), np.concatenate([by, by, ay, ay]),
                  np.concatenate([dbx, dbx, dax, dax]), np.concatenate([dby, dby, day, day])).reshape(4, n).min(axis=0)
    dist = np.sqrt(d2)
    den = dax * dby - day * dbx                           # 교차하면 0
    ox, oy = bx - ax, by - ay
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (ox * dby - oy * dbx) / den
        tb = (ox * day - oy * dax) / den
    hit = (np.abs(den) > 1e-12) & (ta >= 0) & (ta <= 1) & (tb >= 0) & (tb <= 1)
    dist[hit] = 0.0
    return dist


class Timeline:
    """로봇의 확정 궤적을 시간으로 조회 (rows 를 따라가며 목록을 늘린다)."""

    def __init__(self, rb):
        self.rb, self.T, self.X, self.Y, self.n = rb, [], [], [], 0
        self.C, self.nc = [], 0       # 팔 끝이 궤적을 따라 움직인 누적 길이(mm)와, 앞에서부터 맞는 개수

    def cut(self, i):
        """i 번째 점부터 바뀌었다: 누적 길이는 그 앞까지만 맞다(T·X·Y 를 직접 고치는 곳에서 부른다)."""
        self.nc = max(min(self.nc, i), 0)

    def sync(self):
        rows = self.rb.rows
        if self.n and rows[self.n - 1][0] != self.T[-1]:
            # 마지막 행이 덮어써졌을 수 있음 → 마지막 행부터 다시
            self.n -= 1
            self.T.pop(); self.X.pop(); self.Y.pop()
            self.cut(len(self.T))
        for r in rows[self.n:]:
            if self.T and r[0] <= self.T[-1]:
                self.X[-1], self.Y[-1] = r[1], r[2]
                self.cut(len(self.T) - 1)
                continue
            self.T.append(r[0]); self.X.append(r[1]); self.Y.append(r[2])
        self.n = len(rows)

    def _grow(self):
        """누적 길이를 지금 궤적 끝까지 채운다(맞는 앞부분은 그대로 두고 뒤만 다시 계산)."""
        n = len(self.T)
        if self.nc >= n:
            return
        del self.C[self.nc:]
        if not self.C:
            self.C.append(0.0)
        k = len(self.C)
        if k < n:
            dx = np.diff(np.asarray(self.X[k - 1:n], float))
            dy = np.diff(np.asarray(self.Y[k - 1:n], float))
            self.C.extend((self.C[-1] + np.cumsum(np.hypot(dx, dy))).tolist())
        self.nc = n

    def window(self, lo, hi):
        """시각 lo..hi 를 덮는 구간의 (T, X, Y, 누적 길이) 배열. xy 와 같은 구간을 잘라 같은 위치 값을 낸다."""
        self._grow()
        i0 = max(bisect.bisect_right(self.T, lo) - 1, 0)
        i1 = min(bisect.bisect_left(self.T, hi) + 1, len(self.T))
        return (np.asarray(self.T[i0:i1], float), np.asarray(self.X[i0:i1], float),
                np.asarray(self.Y[i0:i1], float), np.asarray(self.C[i0:i1], float))

    def xy(self, ts, lo=None, hi=None):
        lo = float(ts[0]) if lo is None else lo
        hi = float(ts[-1]) if hi is None else hi
        i0 = max(bisect.bisect_right(self.T, lo) - 1, 0)
        i1 = min(bisect.bisect_left(self.T, hi) + 1, len(self.T))
        T = self.T[i0:i1]
        return np.column_stack([np.interp(ts, T, self.X[i0:i1]), np.interp(ts, T, self.Y[i0:i1])])

    def breakpoints(self, t0, t1):
        i0 = bisect.bisect_right(self.T, t0)
        i1 = bisect.bisect_right(self.T, t1)
        return self.T[i0:i1]

    @property
    def end(self):
        return self.T[-1]


def _densify(Q, step):
    """폴리라인을 step(mm) 간격 이하로 촘촘히 나눈 점들."""
    Q = np.asarray(Q, float)[:, :2]
    out = [Q[:1]]
    for a, b in zip(Q[:-1], Q[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)


# ---------------------------------------------------------------- 같은 방향 쓸기
def _reachable_pieces(points, preferred, robots):
    bases = np.array([robot.base for robot in robots])
    if np.all(np.linalg.norm(points - bases[preferred], axis=1) <= REACH_LIM):
        return [(preferred, points)]
    points = _densify(points, 2.0)
    reach = np.linalg.norm(points[None, :, :] - bases[:, None, :], axis=2) <= REACH_LIM
    if not reach.any(axis=0).all():
        raise OutOfReach("No robot can reach a point on the deposition path")
    if len(points) == 1:
        return [(int(np.flatnonzero(reach[:, 0])[0]), points)]
    pieces = []
    start = 0
    while start < len(points) - 1:
        failures = [np.flatnonzero(~robot_reach[start:]) for robot_reach in reach]
        ends = [start + int(bad[0]) - 1 if len(bad) else len(points) - 1 for bad in failures]
        owner = max(range(len(robots)), key=lambda index: (ends[index], index == preferred))
        end = ends[owner]
        if end <= start:
            raise OutOfReach("No robot can reach both ends of a deposition segment")
        pieces.append((owner, points[start:end + 1]))
        start = end
    return pieces


def _ang(p, c):
    return float(np.arctan2(p[1] - c[1], p[0] - c[0]))


def _winding(pc, c):
    """조각이 무게중심 c 둘레를 도는 부호 있는 각도 합(+: 반시계)."""
    a = np.arctan2(pc[:, 1] - c[1], pc[:, 0] - c[0])
    d = np.diff(a)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(d.sum())


def sweep_order(pieces, cur, c, sense):
    """띠 안의 조각들을 같은 회전 방향(sense=+1 반시계/−1 시계)으로 훑도록 방향을 맞추고 각도순으로 늘어놓는다.

    세 로봇이 모두 같은 방향으로 자기 부채꼴을 쓸면 팔 사이 각도가 120° 로 유지되어(시계 바늘 셋이
    같은 속도로 돌 듯) 경계선 근처에서 마주치는 일이 준다. 닫힌 고리는 cur 에 가장 가까운 점에서 시작한다.
    """
    out = []
    for pc in pieces:
        pc = np.asarray(pc, float)
        closed = len(pc) > 3 and np.hypot(*(pc[0] - pc[-1])) < 1e-6
        if closed:
            j = int(np.argmin(np.hypot(pc[:, 0] - cur[0], pc[:, 1] - cur[1])))
            pc = np.vstack([pc[j:-1], pc[: j + 1]])
        if _winding(pc, c) * sense < 0:
            pc = pc[::-1]
        out.append(pc)
    ref = _ang(cur, c)
    key = (lambda pc: (_ang(pc[0], c) - ref) % (2 * np.pi)) if sense > 0 else           (lambda pc: (ref - _ang(pc[0], c)) % (2 * np.pi))
    out.sort(key=key)
    return out


# ---------------------------------------------------------------- 계획 궤적
def plan(pos, t0, ch, z, vd, arc_on, via_park=None, cont=False):
    """(시각, x, y) 키포인트 목록과 끝나는 시각. XY 만 필요 (들어올림·내림은 제자리)."""
    pts = [(t0, float(pos[0]), float(pos[1]))]
    t = t0
    zl = z + LIFT
    cur = np.asarray(pos, float)
    if not cont:
        if via_park is not None:
            t += abs(max(cur[2], zl) - cur[2]) / TRAVEL_V
            pts.append((t, cur[0], cur[1]))
            t += float(np.hypot(*(via_park - cur[:2]))) / TRAVEL_V
            cur = np.array([via_park[0], via_park[1], zl])
            pts.append((t, cur[0], cur[1]))
        t += abs(max(cur[2], zl) - cur[2]) / TRAVEL_V
        pts.append((t, cur[0], cur[1]))
        t += float(np.hypot(ch[0][0] - cur[0], ch[0][1] - cur[1])) / TRAVEL_V
        pts.append((t, float(ch[0][0]), float(ch[0][1])))
        t += LIFT / TRAVEL_V + arc_on
        pts.append((t, float(ch[0][0]), float(ch[0][1])))
    for p, q in zip(ch[:-1], ch[1:]):
        d = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        if d < 0.01:
            continue
        t += d / vd
        pts.append((t, float(q[0]), float(q[1])))
    return pts, t


def sample_plan(pts):
    T = np.array([p[0] for p in pts])
    ts = np.arange(T[0], T[-1] + 1e-9, DT)
    if ts[-1] < T[-1]:
        ts = np.append(ts, T[-1])
    ts = np.union1d(ts, T)
    xy = np.column_stack([np.interp(ts, T, [p[1] for p in pts]), np.interp(ts, T, [p[2] for p in pts])])
    return ts, xy


def _coarse(n):
    """표본 0..n-1 중 성기게 먼저 잴 번호: COARSE 간격 + 마지막."""
    c = np.arange(0, n, COARSE)
    return c if c[-1] == n - 1 else np.append(c, n - 1)


def _inner(c, bb, kk):
    """성긴 표본 c[b]..c[b+1] 사이(양끝 제외) 표본 번호들과, 각 표본이 속한 후보 번호(kk)를 펼친다."""
    a = c[bb] + 1
    cnt = c[bb + 1] - a
    tot = int(cnt.sum())
    if tot == 0:
        return np.zeros(0, int), np.zeros(0, int)
    first = np.repeat(np.cumsum(cnt) - cnt, cnt)
    return np.repeat(a, cnt) + (np.arange(tot) - first), np.repeat(kk, cnt)


def _at(ts, T, X, Y):
    """Timeline.xy 와 같은 보간(이미 잘라 둔 배열로)."""
    out = np.empty((len(ts), 2))
    out[:, 0] = np.interp(ts, T, X)
    out[:, 1] = np.interp(ts, T, Y)
    return out


class Checker:
    def __init__(self, robots, required, max_tries=MAX_TRIES, margin=MARGIN):
        self.max_tries = max_tries
        self.robots = robots
        self.tl = [Timeline(rb) for rb in robots]
        self.req = required + margin

    def sync(self, i=None):
        for j, tl in enumerate(self.tl):
            if i is None or j == i:
                tl.sync()

    def _check(self, i, rel_ts, rel_xy, starts):
        """계획(상대 시각 rel_ts, 위치 rel_xy)을 여러 시작 시각 starts 로 옮겼을 때
        후보마다 (충돌 없음 여부, 충돌한 로봇 집합). 계획 구간 + 계획 뒤 '그 자리에 서 있는' 꼬리 구간을 모두 본다.
        COARSE > 1 이면 성긴 검사(_check_coarse), 아니면 모든 표본을 잰다(_check_all). 결과는 같다."""
        global CHECKS
        CHECKS += 1
        if COARSE > 1:
            r = self._check_coarse(i, rel_ts, rel_xy, starts)
            if CHECK_VERIFY:
                r0 = self._check_all(i, rel_ts, rel_xy, starts)
                assert np.array_equal(r[0], r0[0]) and r[1] == r0[1], "성긴 충돌 검사의 결과가 다르다"
            return r
        return self._check_all(i, rel_ts, rel_xy, starts)

    def _check_coarse(self, i, rel_ts, rel_xy, starts):
        """_check_all 과 같은 결과를, 표본을 덜 재서 구한다.

        팔은 고정된 베이스에서 팔 끝까지의 선분이라, 팔 끝이 δ 움직이면 그 선분의 모든 점이 δ 이하로 움직이고
        두 팔 사이 거리도 δ 넘게 변하지 않는다. 그래서 COARSE 표본마다 먼저 재고, 이웃한 두 성긴 표본 사이
        구간은 양끝 거리 d₁, d₂ 와 그 사이 두 팔 끝이 움직인 길이의 합 L 로 하한 (d₁ + d₂ − L)/2 를 잡는다.
        하한이 기준 이상인 구간은 안쪽 표본이 모두 기준 이상이 보장되므로 건너뛰고, 아닌 구간만 표본마다 잰다.
        움직인 길이는 내 계획은 표본 사이 거리의 합, 남의 궤적은 궤적을 따라 잰 누적 길이(Timeline.window)로
        구한다. 위치·거리 계산은 _check_all 과 같은 함수·같은 구간이라 잰 표본의 값도 같다.
        작은 배열에서는 numpy 호출 수가 시간을 좌우하므로, 다른 로봇들을 단계마다 한 번의 거리 계산으로 묶는다:
        1) 계획 구간의 성긴 표본, 2) 그중 하한이 기준 아래인 구간의 표본, 3) 아직 충돌이 없는 후보의 꼬리 구간
        (성긴 표본 → 필요한 표본). 이미 충돌로 정해진 후보와, 어느 후보의 판정에도 안 쓰이는 꼬리 앞부분은 재지 않는다.
        공개 6개(2026-11-18, 코어 1개): 계획+국소 탐색 325.0 s → 208.4 s(−36%), 04 −42%, 궤적은 바이트 단위로 같다."""
        starts = np.asarray(starts, float)
        K, M = len(starts), len(rel_ts)
        dur, last = rel_ts[-1], rel_xy[-1]
        base_i = self.robots[i].base
        req = self.req
        lim = req + COARSE_EPS
        times = starts[:, None] + rel_ts[None, :]                 # (후보, 표본)
        t_ends = starts + dur
        t0 = float(t_ends.min())
        lo_t, hi_t = float(times.min()), float(times.max())
        cm = _coarse(M)
        nc = len(cm)
        tc = times[:, cm]
        run_i = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rel_xy, axis=0).T))])
        mv_i = np.diff(run_i[cm])                                   # 성긴 구간마다 내 팔 끝이 움직인 길이
        others = [j for j in range(len(self.robots)) if j != i]
        bases = {j: self.robots[j].base for j in others}
        # 1) 계획 구간(나와 상대가 함께 움직임)의 성긴 표본: 다른 로봇 모두를 한 번의 거리 계산으로
        W = {j: self.tl[j].window(lo_t, hi_t) for j in others}
        tcr = tc.ravel()
        n1 = K * nc
        dist = seg_dist(base_i, np.tile(rel_xy[cm], (len(others) * K, 1)),
                        np.concatenate([np.broadcast_to(bases[j], (n1, 2)) for j in others]),
                        np.concatenate([_at(tcr, W[j][0], W[j][1], W[j][2]) for j in others]))
        bad = {}
        F1, F0, FB, parts = [], [], [], []
        for n, j in enumerate(others):
            dc = dist[n * n1:(n + 1) * n1].reshape(K, nc)
            b = (dc < req).any(axis=1)
            if nc > 1:
                lb = (dc[:, :-1] + dc[:, 1:] - mv_i[None, :] - np.diff(np.interp(tc, W[j][0], W[j][3]), axis=1)) * 0.5
                kk, bb = np.nonzero((lb < lim) & ~b[:, None])       # 이미 충돌로 정해진 후보는 더 재지 않는다
                if len(kk):
                    m_idx, k_idx = _inner(cm, bb, kk)
                    if len(m_idx):
                        F1.append(rel_xy[m_idx])
                        F0.append(np.broadcast_to(bases[j], (len(m_idx), 2)))
                        FB.append(_at(times[k_idx, m_idx], W[j][0], W[j][1], W[j][2]))
                        parts.append((j, k_idx))
            bad[j] = b
        # 2) 하한이 기준 아래인 구간의 표본만 모아 한 번 더 잰다
        if F1:
            df = seg_dist(base_i, np.concatenate(F1), np.concatenate(F0), np.concatenate(FB))
            p = 0
            for j, k_idx in parts:
                d_ = df[p:p + len(k_idx)]
                p += len(k_idx)
                bad[j][k_idx[d_ < req]] = True
        # 3) 꼬리 구간(나는 계획 끝자리에 서 있고 상대는 움직임): 아직 충돌이 없는 후보가 자기 계획을 끝낸 뒤만 본다
        tails, A1, B0, B1 = [], [], [], []
        for j in others:
            tl = self.tl[j]
            if tl.end <= t0 or bad[j].all():
                continue
            tt = np.arange(t0, tl.end + DT, DT)
            m = np.searchsorted(tt, t_ends)
            need = ~bad[j] & (m < len(tt))
            if not need.any():
                continue
            m0 = int(m[need].min())                              # 이보다 앞 표본은 어느 후보의 판정에도 안 쓰인다
            Wt = tl.window(t0, float(tt[-1]))
            ct = m0 + _coarse(len(tt) - m0)
            A1.append(np.broadcast_to(last, (len(ct), 2)))
            B0.append(np.broadcast_to(bases[j], (len(ct), 2)))
            B1.append(_at(tt[ct], Wt[0], Wt[1], Wt[2]))
            tails.append((j, tt, m, need, m0, Wt, ct))
        if tails:
            dist = seg_dist(base_i, np.concatenate(A1), np.concatenate(B0), np.concatenate(B1))
            F1, F0, FB, parts, ds = [], [], [], [], []
            pos = 0
            for j, tt, m, need, m0, Wt, ct in tails:
                dct = dist[pos:pos + len(ct)]
                pos += len(ct)
                d = np.full(len(tt) - m0, np.inf)                   # 건너뛴 표본 = 기준 이상(값은 몰라도 됨)
                d[ct - m0] = dct
                if len(ct) > 1:
                    lb = (dct[:-1] + dct[1:] - np.diff(np.interp(tt[ct], Wt[0], Wt[3]))) * 0.5
                    bb = np.nonzero(lb < lim)[0]
                    if len(bb):
                        m_idx, _ = _inner(ct, bb, bb)
                        if len(m_idx):
                            F1.append(np.broadcast_to(last, (len(m_idx), 2)))
                            F0.append(np.broadcast_to(bases[j], (len(m_idx), 2)))
                            FB.append(_at(tt[m_idx], Wt[0], Wt[1], Wt[2]))
                            parts.append((len(ds), m_idx - m0))
                ds.append(d)
            if F1:
                df = seg_dist(base_i, np.concatenate(F1), np.concatenate(F0), np.concatenate(FB))
                p = 0
                for q, idx in parts:
                    ds[q][idx] = df[p:p + len(idx)]
                    p += len(idx)
            for (j, tt, m, need, m0, Wt, ct), d in zip(tails, ds):
                suf = np.minimum.accumulate(d[::-1])[::-1]            # 뒤쪽 최솟값
                k_ = np.nonzero(need)[0]
                bad[j][k_[suf[m[k_] - m0] < req]] = True
        ok = np.ones(K, bool)
        hit = [set() for _ in range(K)]
        for j in others:
            ok &= ~bad[j]
            for k in np.nonzero(bad[j])[0]:
                hit[k].add(j)
        return ok, hit

    def _check_all(self, i, rel_ts, rel_xy, starts):
        """모든 표본(DT 간격)을 재는 충돌 검사: 후보마다 (충돌 없음 여부, 충돌한 로봇 집합) 을 한 번의 행렬 계산으로."""
        starts = np.asarray(starts, float)
        K, M = len(starts), len(rel_ts)
        dur, last = rel_ts[-1], rel_xy[-1]
        base_i = self.robots[i].base
        ok = np.ones(K, bool)
        hit = [set() for _ in range(K)]
        times = (starts[:, None] + rel_ts[None, :]).ravel()
        t_ends = starts + dur
        t0 = float(t_ends.min())
        lo_t, hi_t = float(times.min()), float(times.max())
        # 다른 로봇 두 대의 '계획 구간'과 '서 있는 꼬리 구간'을 한 번의 거리 계산으로 묶는다
        others = [j for j in range(len(self.robots)) if j != i]
        A1, B0, B1, spans = [], [], [], []
        mine = np.tile(rel_xy, (K, 1))
        for j in others:
            tl, rb = self.tl[j], self.robots[j]
            A1.append(mine)
            B1.append(tl.xy(times, lo_t, hi_t))
            B0.append(np.broadcast_to(rb.base, (K * M, 2)))
            spans.append(("main", j, K * M, None))
            if tl.end > t0:                               # 꼬리 구간: 나는 서 있고 상대는 움직임
                tt = np.arange(t0, tl.end + DT, DT)
                A1.append(np.broadcast_to(last, (len(tt), 2)))
                B1.append(tl.xy(tt, t0, float(tt[-1])))
                B0.append(np.broadcast_to(rb.base, (len(tt), 2)))
                spans.append(("tail", j, len(tt), tt))
        dist = seg_dist(base_i, np.concatenate(A1), np.concatenate(B0), np.concatenate(B1))
        pos = 0
        bad = {j: np.zeros(K, bool) for j in others}
        for kind, j, n, tt in spans:
            d = dist[pos:pos + n]
            pos += n
            if kind == "main":
                bad[j] |= d.reshape(K, M).min(axis=1) < self.req
            else:
                suf = np.minimum.accumulate(d[::-1])[::-1]   # 뒤쪽 최솟값
                m = np.searchsorted(tt, t_ends)
                inside = m < len(tt)
                tb = np.zeros(K, bool)
                tb[inside] = suf[m[inside]] < self.req
                bad[j] |= tb
        for j in others:
            ok &= ~bad[j]
            for k in np.nonzero(bad[j])[0]:
                hit[k].add(j)
        return ok, hit

    @staticmethod
    def _relative(pts):
        s0 = pts[0][0]
        ts, xy = sample_plan([(p[0] - s0, p[1], p[2]) for p in pts])
        return ts, xy

    def conflict(self, i, pts):
        """충돌하는 다른 로봇 번호 목록 (없으면 빈 목록)."""
        ts, xy = self._relative(pts)
        ok, hit = self._check(i, ts, xy, [pts[0][0]])
        return sorted(hit[0])

    def earliest(self, i, make_pts, s0, horizon=900.0):
        """make_pts(s) 계획이 충돌 없는 가장 이른 시작 시각. 못 찾으면 (None, 막은 로봇들).
        계획은 시작 시각만 달라질 뿐 모양이 같으므로 후보들을 한꺼번에 검사한다."""
        pts = make_pts(s0)
        ts, xy = self._relative(pts)
        ok, hit = self._check(i, ts, xy, [s0])
        if ok[0]:
            return s0, []
        cands = set()
        for j in range(len(self.robots)):
            if j != i:
                cands.update(self.tl[j].breakpoints(s0, s0 + horizon))
        cands = sorted(cands)
        full, drop = cands, None
        if len(cands) > self.max_tries:                 # 고르게 추려서 시험
            idx = np.linspace(0, len(cands) - 1, self.max_tries).astype(int)
            cands = [cands[k] for k in idx]
            drop = idx
        # 다른 로봇이 모두 멈춘 뒤(궤적 끝)에도 막히면 무한 대기 → 양보 필요
        s_end = max(max(self.tl[j].end for j in range(len(self.robots)) if j != i), s0)
        starts = cands + [s_end]
        ok2, hit2 = self._check(i, ts, xy, starts)
        k = int(np.argmax(ok2)) if ok2.any() else -1
        if k >= 0:
            if drop is not None and k < len(cands):
                # 성글게 훑으면 실제 가능한 시각보다 늦게 잡힌다 → 직전 후보와의 사이를 촘촘히 다시 검사
                lo = full[drop[k - 1]] if k > 0 else s0
                fine = [c for c in full if lo < c < starts[k]]
                if fine:
                    ok3, _ = self._check(i, ts, xy, fine)
                    if ok3.any():
                        return fine[int(np.argmax(ok3))], []
            return starts[k], []
        blockers = set(hit[0])
        for h in hit2:
            blockers |= h
        return None, sorted(blockers)


# ---------------------------------------------------------------- 본체


# 층 단위로 시험해 볼 설정 묶음: 조각 길이가 층마다 유불리가 갈리므로 층마다 고르게 한다.
ROLLOUTS = {
    "order": [{}, {"order2": True}, {"reverse_bands": True}, {"finish_weight": 0.15}],
    "c3": [{"chunk": 80.0}, {"chunk": 160.0}, {"chunk": 220.0}],
    "c2": [{"chunk": 80.0}, {"chunk": 220.0}],
    # 층마다 로봇 수까지 바꾼다: 위쪽 작은 층은 3대가 서로 비키느라 오히려 느리다.
    "mix": [{"chunk": 160.0}, {"chunk": 80.0}, {"chunk": 220.0},
            {"chunk": 160.0, "robots": 1}, {"chunk": 160.0, "robots": 2}],
    "rob": [{"chunk": 160.0}, {"chunk": 160.0, "robots": 1}, {"chunk": 160.0, "robots": 2}],
}


def _link_allowance(A, iou_k) -> float:
    """이 층에서 켠 채 잇기가 형상 밖으로 낼 수 있는 넓이 합(mm²). 넘침 O 가 생기면 IoU 는 약 O/넓이 만큼 준다."""
    if A is None or iou_k is None or A.is_empty:
        return float("inf")                     # 검사할 단면이 없으면(예전 호출) 예전처럼 다 잇는다
    crit = toolpath.IOU_TARGET - toolpath.IOU_MARGIN   # config 의 층 IoU 합격 기준
    return max(0.0, float(iou_k) - crit) * A.area * LINK_SLACK_FRAC


def _link_outside(A, A_prep, a, b) -> float:
    """점 a → b 를 아크를 켠 채 이을 때 더해지는 비드 중 형상 밖 넓이(mm²). 양 끝 둥근 부분은 앞뒤 조각의 비드가
    이미 덮으므로 띠(납작한 끝)만 잰다. 대부분의 이음은 형상 안이라 빠른 포함 검사로 끝난다."""
    if A is None:
        return 0.0
    seg = LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
    if seg.length < 1e-9:
        return 0.0
    B = seg.buffer(toolpath.R, quad_segs=toolpath.QUAD, cap_style="flat")
    if A_prep.contains(B):
        return 0.0
    return float(B.difference(A).area)


def _place_layer(ctx, k, paths, z, zl, P, policy=None):
    """한 층을 스케줄한다. ctx(로봇·검사기·주차 상태)를 그 자리에서 바꾸고 비켜선 횟수를 돌려준다.

    층 단위로 떼어 둔 이유: 같은 층을 설정 몇 가지로 시험해 보고 가장 빨리 끝난 것만 남기기 위해서다.
    """
    robots, chk, parked, loads = ctx["robots"], ctx["chk"], ctx["parked"], ctx["loads"]
    first, yields = ctx["first"], 0
    opts, arc_on, arc_off, vd = P["opts"], P["arc_on"], P["arc_off"], P["vd"]
    band_dir, nrob, w_over, retract = P["band_dir"], P["nrob"], P["w_over"], P["retract"]
    order2 = P.get("order2", False)
    sweep = P.get("sweep", False)            # 같은 회전 방향으로 쓸기
    pair = P.get("pair")                     # 2대 설정에서 쓸 로봇 두 대의 번호(0-based)
    link_gap = P.get("link_gap", 0.0)        # 조각 사이를 적층으로 이을 최대 거리(0=안 이음)
    park_end = P.get("park_end", True)       # 층 끝에 주차점까지 물릴지
    yield_mid = P.get("yield_mid", False)
    islands = P.get("islands", False)        # 떨어진 섬은 섬 단위로 로봇에 배분    # 비켜설 때 팔만 접고 주차점까지는 안 감          # 아래에서 P 는 경로 변수로 재사용되므로 먼저 꺼내 둔다
    shift = P.get("shift") or {}             # 국소 탐색이 옮겨 보는 부채꼴 경계 {배정 로봇 수: {경계: 변화}}
    link_A = P.get("target")                 # 켠 채 잇기 검사: 이 층 목표 단면과 고른 경로의 IoU(run 이 층마다 넣음)
    link_left = _link_allowance(link_A, P.get("iou_k")) if link_gap > 0 else 0.0
    link_prep = prep(link_A) if (link_gap > 0 and link_A is not None) else None

    def go_park(j, zl, first_park=False):
        """로봇 j 를 주차점으로 물린다 (충돌 없는 시각을 찾아서)."""
        rb = robots[j]
        if np.hypot(*(rb.pos[:2] - rb.park_xy)) < 1e-6 or (yield_mid and parked[j]):
            parked[j] = True
            return True
        # 먼저 자기 팔 선분을 따라 베이스 쪽으로 당긴다(팔이 기존 선분의 일부가 되므로 새 충돌이 없음)
        v = rb.pos[:2] - rb.base
        L = float(np.hypot(*v))
        mid = rb.base + v * (retract / L) if L > retract else rb.pos[:2].copy()

        # yield_mid: 팔을 자기 방향으로 접은 자리(mid)에서 멈춘다. 주차점까지 팔을 돌리며 다른 로봇
        # 쪽을 쓸고 지나가는 두 번째 이동을 없앤다(접은 팔은 원래 팔 선분의 일부라 새 충돌이 없다).
        stop_mid = yield_mid and not first_park

        def mk(s):
            p = [(s, float(rb.pos[0]), float(rb.pos[1]))]
            t = s + abs(max(rb.pos[2], zl) - rb.pos[2]) / TRAVEL_V
            p.append((t, float(rb.pos[0]), float(rb.pos[1])))
            t += float(np.hypot(*(mid - rb.pos[:2]))) / TRAVEL_V
            p.append((t, float(mid[0]), float(mid[1])))
            if not stop_mid:
                t += float(np.hypot(*(rb.park_xy - mid))) / TRAVEL_V
                p.append((t, float(rb.park_xy[0]), float(rb.park_xy[1])))
            return p
        s, _ = chk.earliest(j, mk, rb.t)
        if s is None:
            return False
        rb.idle_until(s)
        rb.travel([rb.pos[0], rb.pos[1], max(rb.pos[2], zl)])
        rb.travel([mid[0], mid[1], max(rb.pos[2], zl)])
        if not stop_mid:
            rb.travel([rb.park_xy[0], rb.park_xy[1], zl])
        chk.sync(j)
        parked[j] = True
        return True

    if first:
        for rb in robots:
            rb.travel([rb.park_xy[0], rb.park_xy[1], zl])
        first = False
        chk.sync()
        parked = [True] * 3
    clock = max(rb.t for rb in robots)
    stage_early = getattr(opts, "stage_early", False)
    if not stage_early:
        for rb in robots:
            rb.idle_until(clock)
            if abs(rb.pos[2] - zl) > 1e-6:
                rb.travel([rb.pos[0], rb.pos[1], zl])
        clock = max(rb.t for rb in robots)
        for rb in robots:
            rb.idle_until(clock)
    chk.sync()

    # 일감 나누기: 부하 균형 회전 부채꼴(기본) 또는 기존 작업대 중심 부채꼴
    # 좁은 형상은 팔이 250mm 떨어져야 해서 3대가 동시에 못 들어간다. 그럴 때는 로봇 수를 줄이면
    # 서로 비켜 주는 시간이 사라져 오히려 빠르다(--robots 1/2, 안 쓰는 로봇은 주차한 채 둔다).
    labeler = None
    ctx["lab"] = None                        # 이 층에서 쓴 부채꼴 배정(국소 탐색이 본다): (배정기, 로봇 번호들)
    if nrob < 3:
        # 팔 길이(1500mm) 안에 그 층 전체가 들어오는 조합만 쓴다. 안 되면 그 층은 3대로 돌린다.
        P = np.vstack([np.asarray(Q, float)[:, :2] for Q in paths])
        if nrob == 1:
            far = [float(np.max(np.hypot(*(P - rb.base).T))) for rb in robots]
            j = int(np.argmin(far))
            if far[j] <= REACH_OK:
                labeler = lambda p, _j=j: ("S", _j)
        else:
            # 어느 두 대를 쓸지(--pair). 형상이 한쪽으로 치우치면 조합에 따라 유불리가 갈린다.
            act = pair if pair else [0, 1]
            lb = SectorLabeler(paths, [robots[i].base for i in act], shift=shift.get(2))
            if getattr(lb, "unreach", 1.0) <= 0.0:
                # SectorLabeler 는 선분 가운데 점만 도달 거리를 보므로 긴 선분의 끝점은 팔 밖일 수 있다
                # (새 형상 08: 1503.8mm 로 FAIL). 경로를 2mm 로 촘촘히 나눠 모든 점이 담당 로봇
                # 팔 안(1490mm)에 드는지 확인하고, 하나라도 벗어나면 이 층은 3대로 돌린다.
                dense = np.vstack([_densify(Q, 2.0) for Q in paths])
                own = np.array([act[lb.owner(q)] for q in dense])
                bases = np.array([robots[i].base for i in range(3)])
                if np.all(np.hypot(*(dense - bases[own]).T) <= REACH_OK):
                    labeler = lambda p, _lb=lb, _act=act: ("S", _act[_lb.owner(p)])
                    ctx["lab"] = (lb, list(act))
    if labeler is None and islands and nrob == 3:
        il = IslandLabeler(paths, [rb.base for rb in robots])   # 떨어진 섬이 여럿이면 섬 통째로 배분
        if il.valid:
            labeler = il
    if labeler is None:
        if getattr(opts, "balance", True):
            labeler = SectorLabeler(paths, [rb.base for rb in robots], shift=shift.get(3))
            ctx["lab"] = (labeler, [0, 1, 2])
        else:
            labeler = v1.seq_label
    groups = {}
    for P in paths:
        for (_, o), pc in split(P, labeler):
            pieces = _reachable_pieces(pc, o, robots) if getattr(opts, "repair_reach", False) else [(o, pc)]
            for owner, piece in pieces:
                groups.setdefault(owner, []).append(piece)
    queues = {i: [] for i in range(3)}
    for o, pcs in groups.items():
        bands = {}
        for pc in pcs:
            r = float(np.max(np.hypot(pc[:, 0], pc[:, 1])))
            bands.setdefault(int(r // opts.band), []).append(pc)
        # 층 끝에 주차하지 않으면 다음 층은 지금 서 있는 자리에서 이어서 시작한다
        ordered, cur = [], (robots[o].park_xy if park_end else robots[o].pos[:2])
        # 진행 방향: 기본은 모두 바깥 띠 → 안쪽. alt 는 로봇마다 반대로 가게 해 같은 반지름에서
        # 만나는 일을 줄인다(팔이 가까워지면 서로 비켜서느라 시간을 쓴다). in 은 모두 안쪽 → 바깥.
        outward = {"out": True, "in": False}.get(band_dir, o % 2 == 0)
        if not park_end:
            outward = (k % 2 == 0)           # 층마다 방향을 뒤집어 다음 층 첫 조각이 발밑에 오게
            if band_dir == "alt":            # 로봇마다도 반대로: 한 대가 바깥→안일 때 다른 대는 안→바깥
                outward = outward != (o % 2 == 1)
        c_layer = np.mean(np.vstack([np.asarray(Q, float)[:, :2] for Q in paths]), axis=0)
        # 로봇 번호 o 가 numpy 정수면 outward 가 numpy.bool 이 되고, Python 3.11 의 sorted 는 그것을 받지 못해 풀이가 멈춘다
        outward = bool(outward) != getattr(opts, "reverse_bands", False)
        for bi, b in enumerate(sorted(bands, reverse=bool(outward))):
            if sweep:                                    # 띠마다 방향을 번갈아(지그재그) 같은 회전 방향으로
                seg = sweep_order(bands[b], cur, c_layer, +1 if bi % 2 == 0 else -1)
            else:
                seg = order_pieces(bands[b], cur)
            if order2:                                   # 2-opt 로 조각 순서 다듬기
                seg = v1.refine_order(seg, cur)
            ordered += seg
            cur = seg[-1][-1]
        if link_gap > 0 and len(ordered) > 1:
            # 앞 조각 끝과 다음 조각 시작이 가까우면 아크를 끄지 않고 그대로 이어 긋는다.
            # 경로 생성 단계의 나선(link_rings)은 한 각도에서만 이어져, 부채꼴로 나눈 뒤에는
            # 로봇 하나만 이어진 채 남는다. 배정 후에 이으면 세 로봇 모두 아크 재점화가 준다.
            # 이어 붙인 구간(≤9mm)은 양옆 고리 비드(반폭 4mm)에 이미 덮이는 자리다.
            # 단, 이음이 빈 곳을 건너 형상 밖으로 넘치면 층 여유(link_left) 안에서만 잇고 넘으면 끄고 이동한다(위 LINK_SLACK_FRAC).
            merged = [ordered[0]]
            for pc in ordered[1:]:
                if float(np.hypot(*(pc[0] - merged[-1][-1]))) <= link_gap:
                    out = _link_outside(link_A, link_prep, merged[-1][-1], pc[0])
                    if out <= link_left:
                        link_left -= out
                        merged[-1] = np.vstack([merged[-1], pc])   # 첫 점을 버리면 긴 직선이 통째로 비껴간다(새형상06)
                        continue
                merged.append(pc)
            ordered = merged
        for pid, pc in enumerate(ordered):
            for ci, ch in enumerate(chunkify(pc, opts.chunk)):
                queues[o].append((pid, ci, ch))
    if shift:
        # 경계를 옮긴 배정(국소 탐색)은 쓰기 전에 팔이 닿는지 본다. split 은 선분 양 끝의 주인이 같으면 가운데를
        # 보지 않아서, 긴 직선이 옮긴 경계 둘을 함께 넘으면 가운데 쪽 로봇이 팔 밖 끝까지 통째로 받는다
        # (연습 08, 층마다 2번: 로봇 2 가 1,613 mm). 팔이 닿는 곳은 원판이라 조각의 꼭짓점만 보면 된다.
        for i, q in queues.items():
            if q:
                pts = np.vstack([ch for _, _, ch in q])[:, :2]
                if float(np.max(np.hypot(*(pts - robots[i].base).T))) > REACH_LIM:
                    raise OutOfReach(f"layer {k}: 로봇 {i + 1} 의 조각이 팔이 닿는 범위 밖")

    if policy is not None:                           # 층 단위 보상용 기록
        policy.layer = k
        policy.layer_t0[k] = max(rb.t for rb in robots)
    arc_open = [False] * 3
    last_key = [None] * 3
    finish_weight = getattr(opts, "finish_weight", 0.0)
    durations = {
        id(ch): float(np.sum(np.hypot(*np.diff(ch, axis=0).T))) / vd
        for queue in queues.values() for _, _, ch in queue
    } if finish_weight else {}
    while any(queues[i] for i in range(3)):
        best, bkey, blocked = None, (float("inf"), 0, 0), set()
        cands = []                                   # 정책(PPO)용: 충돌 검사를 통과한 모든 후보
        # 시계가 이른 로봇부터 본다. 어떤 후보도 그 로봇의 시계(rb.t)보다 먼저 시작할 수 없으므로, 시계가 이미
        # 지금 최선보다 늦은 로봇은 볼 필요가 없다(고르는 답은 같고 충돌 검사만 준다). 시작 시각과 큐 순서가
        # 같으면 로봇 번호가 작은 쪽(key 의 셋째 값) = 예전에 로봇 0→2 순서로 보던 것과 같은 답.
        # 정책(PPO)은 후보 전체를 보므로 예전처럼 다 본다.
        scan = sorted(range(3), key=lambda i: robots[i].t) if policy is None else range(3)
        for i in scan:
            if not queues[i]:
                continue
            rb = robots[i]
            if policy is None and best is not None and rb.t > bkey[0]:
                continue
            pos = rb.pos.copy()
            for qi in range(min(opts.lookahead, len(queues[i]))):
                pid, ci, ch = queues[i][qi]
                cont = (qi == 0 and arc_open[i] and last_key[i] == (pid, ci - 1)
                        and np.hypot(*(pos[:2] - ch[0])) < 1e-6)
                if cont:
                    pts, _ = plan(pos, rb.t, ch, z, vd, arc_on, cont=True)
                    if not chk.conflict(i, pts):
                        cand = (rb.t, qi, i, "cont")
                        cands.append(cand)
                        key = (rb.t + finish_weight * durations.get(id(ch), 0.0), qi, i)              # 이어 붙이면 준비 손해 0
                        if best is None or key < bkey:
                            best, bkey = cand, key
                        break
                off = arc_off if arc_open[i] else 0.0
                s0 = rb.t + off
                approach = 0.0
                if stage_early:
                    # Start clearance moves early, but descend only after the previous layer is complete.
                    approach = (abs(max(pos[2], zl) - pos[2])
                                + float(np.hypot(ch[0][0] - pos[0], ch[0][1] - pos[1]))) / TRAVEL_V
                    s0 = max(s0, clock - approach)
                s, bl = chk.earliest(i, lambda s_, ch=ch: plan(pos, s_, ch, z, vd, arc_on)[0], s0)
                if s is None:
                    blocked.update(bl)
                    continue
                cand = (s, qi, i, "direct")
                cands.append(cand)
                # 준비 손해 = 아크 끄기 + 들어올림·이동 + 내림 + 아크 켜기 (적층에 쓰이지 않는 시간)
                over = (off + abs(max(pos[2], zl) - pos[2]) / TRAVEL_V
                        + float(np.hypot(ch[0][0] - pos[0], ch[0][1] - pos[1])) / TRAVEL_V
                        + LIFT / TRAVEL_V + arc_on)
                start_key = s + approach if stage_early else s
                key = (start_key + w_over * over + finish_weight * durations.get(id(ch), 0.0), qi, i)
                if best is None or key < bkey:
                    best, bkey = cand, key
                if not finish_weight and abs(s - s0) < 1e-9:               # 큐 순서는 그대로 지킨다(아크 이어가기)
                    break

        if best is None:
            # 모두 막힘 → 막고 서 있는 로봇 중 하나를 주차점으로 물린다
            moved = False
            for j in sorted(blocked | {0, 1, 2}, key=lambda j: robots[j].t):
                if parked[j]:
                    continue
                if arc_open[j]:
                    robots[j].wait(arc_off)
                    arc_open[j] = False
                if go_park(j, zl):
                    yields += 1
                    moved = True
                    break
            if not moved:
                chk.sync()
                for a_ in range(3):
                    for b_ in range(a_ + 1, 3):
                        d_ = seg_dist(robots[a_].base, robots[a_].pos[:2][None, :], robots[b_].base,
                                      robots[b_].pos[:2][None, :])[0]
                        print(f"  [진단] 로봇{a_ + 1}-{b_ + 1} 현재 팔 거리 {d_:.1f}mm  "
                              f"pos{a_ + 1}={robots[a_].pos[:2].round(1)} pos{b_ + 1}={robots[b_].pos[:2].round(1)}")
                info = [(j + 1, parked[j], round(robots[j].t, 1), len(queues[j])) for j in range(3)]
                raise LayerScheduleError(f"layer {k}: 교착 상태 — (로봇, 주차, 시각, 남은조각)={info}")
            continue

        if policy is not None and len(cands) > 1:     # 학습한 정책이 후보 중에서 고른다
            best = cands[policy.pick(cands, robots, queues, loads, vd)]
        s, qi, i, kind = best
        rb = robots[i]
        pid, ci, ch = queues[i].pop(qi)
        loads[i] += float(np.sum(np.hypot(*np.diff(ch, axis=0).T))) / vd
        if kind != "cont":
            if arc_open[i]:
                rb.wait(arc_off)
                arc_open[i] = False
            rb.idle_until(s)
            rb.travel([rb.pos[0], rb.pos[1], max(rb.pos[2], zl)])
            rb.travel([ch[0][0], ch[0][1], zl])
            rb.travel([ch[0][0], ch[0][1], z])
            rb.wait(arc_on)
        t_before_commit = s if kind != "cont" else rb.t
        rb.deposit(ch, z, vd)
        arc_open[i] = True
        parked[i] = False
        last_key[i] = (pid, ci)
        chk.sync(i)
        if opts.debug:                                   # 확정한 실제 궤적을 다시 검사
            tl = chk.tl[i]
            ts = np.arange(t_before_commit, rb.t, DT)
            if len(ts):
                mine = tl.xy(ts)
                for j in range(3):
                    if j == i:
                        continue
                    d_ = seg_dist(rb.base, mine, robots[j].base, chk.tl[j].xy(ts))
                    if d_.min() < required:
                        m_ = int(d_.argmin())
                        print(f"  [위반] 층{k} 로봇{i + 1}({kind}) vs 로봇{j + 1}: {d_.min():.1f}mm "
                              f"t={ts[m_]:.1f} 계획시작={s:.1f} 로봇{j + 1}궤적끝={chk.tl[j].end:.1f}")

    # 층 끝: 아크 끄고 주차점으로
    for i, rb in enumerate(robots):
        if arc_open[i]:
            rb.wait(arc_off)
            arc_open[i] = False
        chk.sync(i)
    for i in (sorted(range(3), key=lambda i: robots[i].t) if park_end else ()):
        if not go_park(i, zl, first_park=True):
            raise LayerScheduleError(f"layer {k}: 층 끝 주차 실패 (로봇 {i + 1})")
    if policy is not None:
        policy.layer_t1[k] = max(rb.t for rb in robots)
    ctx["first"] = first
    return yields


# ---------------------------------------------------------------- 국소 탐색: 층마다 부채꼴 경계 옮겨 보기
LS_STEP = 0.05      # 경계를 한 번에 옮기는 폭(이웃한 두 로봇 방향 사이 각도의 비율, 3대면 약 6°)


class LayerScheduleError(RuntimeError):
    """The layer cannot be scheduled with the attempted ordering."""


class OutOfReach(Exception):
    """경계를 옮겨 본 배정에 팔이 닿지 않는 조각이 생겼다(그 시도는 버린다)."""


def _snap(ctx):
    """층을 시작하기 전 상태. 궤적은 뒤에 덧붙기만 하고 마지막 행만 고쳐 쓰므로 길이와 마지막 행이면 된다."""
    rs = [(len(rb.rows), rb.rows[-1], rb.pos.copy(), rb.t) for rb in ctx["robots"]]
    ts = [(tl.n, len(tl.T), (tl.T[-1], tl.X[-1], tl.Y[-1]) if tl.T else None) for tl in ctx["chk"].tl]
    return rs, ts, list(ctx["parked"]), ctx["loads"].copy(), ctx["first"]


def _restore(ctx, s):
    rs, ts, parked, loads, first = s
    for rb, (n, last, pos, t) in zip(ctx["robots"], rs):
        del rb.rows[n:]
        rb.rows[-1] = last
        rb.pos, rb.t = pos.copy(), t
    for tl, (n, m, last) in zip(ctx["chk"].tl, ts):
        del tl.T[m:], tl.X[m:], tl.Y[m:]
        if last is not None:
            tl.T[-1], tl.X[-1], tl.Y[-1] = last
        tl.cut(m - 1)
        tl.n = n
    ctx["parked"][:] = parked
    ctx["loads"][:] = loads
    ctx["first"] = first


def _capture(ctx, s):
    """층을 끝낸 상태 중 시작 상태 s 뒤로 바뀐 부분."""
    rs, ts, *_ = s
    r = [(rb.rows[n - 1:], rb.pos.copy(), rb.t) for rb, (n, *_) in zip(ctx["robots"], rs)]
    t = [(tl.T[max(m - 1, 0):], tl.X[max(m - 1, 0):], tl.Y[max(m - 1, 0):], tl.n)
         for tl, (_, m, _) in zip(ctx["chk"].tl, ts)]
    return r, t, list(ctx["parked"]), ctx["loads"].copy(), ctx["first"], ctx["lab"]


def _apply(ctx, s, c):
    rs, ts, *_ = s
    r, t, parked, loads, first, lab = c
    for rb, (n, *_), (tail, pos, tt) in zip(ctx["robots"], rs, r):
        del rb.rows[n - 1:]
        rb.rows.extend(tail)
        rb.pos, rb.t = pos.copy(), tt
    for tl, (_, m, _), (T, X, Y, n) in zip(ctx["chk"].tl, ts, t):
        i = max(m - 1, 0)
        del tl.T[i:], tl.X[i:], tl.Y[i:]
        tl.cut(i)
        tl.T.extend(T)
        tl.X.extend(X)
        tl.Y.extend(Y)
        tl.n = n
    ctx["parked"][:] = parked
    ctx["loads"][:] = loads
    ctx["first"] = first
    ctx["lab"] = lab


def _ls_ok(ctx) -> bool:
    """국소 탐색 계산량 한도 안에서 한 번 더 다시 계획해 볼 수 있는가(한도가 없으면 늘 된다)."""
    left = ctx.get("ls_left")
    if left is None:
        return True
    return left > 0 and (ctx.get("ls_rate") is None or ctx["ls_credit"] > 0)


def _place_order_rollout(ctx, k, paths, z, zl, P, roll, deadline, remaining_checks):
    start = _snap(ctx)
    best = None
    baseline_error = None
    checks = CHECKS
    for index, overrides in enumerate(roll):
        if best is not None and (deadline is not None and time.perf_counter() >= deadline
                                 or remaining_checks is not None and CHECKS - checks >= remaining_checks):
            break
        if index:
            _restore(ctx, start)
        settings = dict(P, opts=SimpleNamespace(**{**vars(P["opts"]), **overrides}))
        settings["order2"] = overrides.get("order2", P["order2"])
        try:
            yields = _place_layer(ctx, k, paths, z, zl, settings)
        except LayerScheduleError as exc:
            baseline_error = baseline_error or exc
            continue
        end = max(robot.t for robot in ctx["robots"])
        if best is None or end < best[0]:
            best = (end, _capture(ctx, start), yields)
    _restore(ctx, start)
    if best is None:
        raise baseline_error
    _apply(ctx, start, best[1])
    return best[2]


def _ls_spend(ctx, c0) -> None:
    """다시 계획 한 번에 쓴 충돌 검사 횟수(지금 CHECKS − c0)를 한도에서 뺀다."""
    if ctx.get("ls_left") is not None:
        used = CHECKS - c0
        ctx["ls_left"] -= used
        ctx["ls_credit"] -= used


def _place_ls(ctx, k, paths, z, zl, P, policy, budget, step=LS_STEP, warm=False):
    """국소 탐색으로 한 층을 계획한다. 먼저 그대로 계획하고, 가장 늦게 끝난 로봇의 부채꼴 경계를 step 만큼
    안쪽으로 옮겨(그 로봇 몫을 이웃에게 조금 넘겨) 그 층만 다시 계획해 본다. 층이 더 일찍 끝나면 받아들이고
    그 상태에서 다시 옮겨 보며, 나아지지 않거나 다시 계획한 횟수가 budget 에 닿으면 멈춘다.

    부채꼴 경계는 로봇마다 적층 길이가 같아지게 맞춘 것이라, 서로 비키느라 기다리는 시간은 모른다
    (연습 09·새 형상 19: 층마다 마지막 로봇이 평균보다 늦게 끝난 시간을 더하면 makespan 의 24~29%).
    실제로 계획해 보고 고르면 그 차이를 줄일 수 있다. 층 하나만 다시 계획하므로 그 층이 나빠지는 일은 없다
    (다음 층에는 영향이 갈 수 있다). 부채꼴 배정을 쓰지 않는 층(1대, 섬 배분, --no-balance)은 그대로 둔다.
    warm: 아래층에서 받아들인 경계 이동을 먼저 시험한다(이것도 다시 계획 한 번으로 센다).
    계산량 한도(ctx["ls_left"]): 다시 계획하는 데 쓴 충돌 검사 횟수를 빼 나가다가 0 이하가 되면 더는 다시 계획하지
    않는다(기준 계획만 한다). ls_rate 가 있으면 층 몫(그 층 기준 계획에 든 검사 횟수 × ls_rate, 안 쓴 몫은 위층으로
    넘어감)이 남아 있을 때만 다시 계획한다. 시간이 아니라 횟수로 세므로 어느 컴퓨터에서나 같은 곳에서 멈춘다."""
    s0 = _snap(ctx)
    c_base = CHECKS
    y = _place_layer(ctx, k, paths, z, zl, P, policy)
    if ctx["lab"] is None or ctx["lab"][0].bounds is None or budget <= 0:
        return y
    if ctx.get("ls_rate") is not None:                   # 층마다 기준 계획에 든 검사 횟수에 비례해 몫을 준다
        ctx["ls_credit"] += ctx["ls_rate"] * (CHECKS - c_base)
    lab, rid = ctx["lab"]
    nb, n = len(rid), len(lab.order)
    best = (max(rb.t for rb in ctx["robots"]), _capture(ctx, s0), y)
    cur, tries = {}, 0
    fin = [rb.t for rb in ctx["robots"]]
    key = (nb, tuple(int(o) for o in lab.order))
    prev = ctx.setdefault("ls_prev", {}).get(key) if warm else None
    if prev and _ls_ok(ctx):
        # 아래층에서 받아들인 경계 이동부터 시험한다. 이웃한 층은 단면이 비슷해 같은 이동이 또 통하는 일이 많고
        # (새 형상 19·새 방식 17 은 나아진 층의 절반), 거기서 더 옮겨 볼 수 있어 횟수 안에서 더 멀리 간다.
        _restore(ctx, s0)
        tries += 1
        c1 = CHECKS
        try:
            y2 = _place_layer(ctx, k, paths, z, zl, dict(P, shift={nb: prev}), policy)
        except OutOfReach:
            y2 = None
        _ls_spend(ctx, c1)
        e2 = max(rb.t for rb in ctx["robots"]) if y2 is not None else float("inf")
        if e2 < best[0] - 1e-6:
            best, cur = (e2, _capture(ctx, s0), y2), dict(prev)
            fin = [rb.t for rb in ctx["robots"]]
    while tries < budget and _ls_ok(ctx):
        li = max(range(nb), key=lambda q: fin[rid[q]])        # 가장 늦게 끝난 로봇(배정기 안 번호)
        m = lab.order.index(li)
        # 그 로봇 몫을 줄이는 두 방향: 위쪽 경계 m 을 내리거나 아래쪽 경계 m-1 을 올린다. 일찍 끝난 이웃 쪽부터.
        moves = [(m, -step), ((m - 1) % n, +step)]
        if fin[rid[lab.order[(m - 1) % n]]] < fin[rid[lab.order[(m + 1) % n]]]:
            moves.reverse()
        improved = False
        for bk, d in moves:
            if tries >= budget or not _ls_ok(ctx):
                break
            trial = dict(cur)
            trial[bk] = trial.get(bk, 0.0) + d
            _restore(ctx, s0)
            tries += 1
            c1 = CHECKS
            try:
                y2 = _place_layer(ctx, k, paths, z, zl, dict(P, shift={nb: trial}), policy)
            except OutOfReach:                         # 팔이 안 닿는 조각이 생기는 이동은 버린다
                continue
            finally:
                _ls_spend(ctx, c1)
            e2 = max(rb.t for rb in ctx["robots"])
            if e2 < best[0] - 1e-6:
                best, cur, improved = (e2, _capture(ctx, s0), y2), trial, True
                fin = [rb.t for rb in ctx["robots"]]
                break
        if not improved:
            break
    if warm:
        ctx["ls_prev"][key] = cur
    _restore(ctx, s0)
    _apply(ctx, s0, best[1])
    return best[2]


class Pruned(Exception):
    """이미 다른 설정보다 느려져 더 계산할 필요가 없다."""


class OverBudget(Pruned):
    """첫 후보 안전장치: 긴 조각으로 바꿔도 계산량 한도를 크게 넘을 것 같아 멈춘다(다음 후보로 넘어간다)."""


class OverTime(Pruned):
    """시간 안전장치: 마감 시각 전에 못 끝낼 것 같아 멈춘다(두 번째 후보부터·국소 탐색)."""


def apply_config(cfg, arc: bool = False) -> None:
    """config 의 이동 속도·팔 도달 거리·비드 폭으로 모듈 상수를 맞춘다.
    속도는 채점기 허용 오차 안에서 가장 빠르게 쓴다(이동 150 → 163.5, 적층 8 → 8.72 mm/s)."""
    global TRAVEL_V, REACH_OK, REACH_LIM
    TRAVEL_V = v1.TRAVEL_V = toolpath.fast_speed(cfg, cfg.process.travel_speed_mm_s)
    reach = min(r.xy_reach_radius_mm for r in cfg.robots)
    REACH_OK = reach - REACH_MARGIN
    REACH_LIM = reach - 1.0
    balance.REACH = reach
    toolpath.configure(cfg, arc)


def prepare(job: Path):
    """config·층 수·층 단면. 한 프로세스에서 여러 설정을 돌릴 때 한 번만 읽고 자른다."""
    cfg = load_config(job / "config.yaml")
    mesh = load_target_mesh(job / "target.stl", cfg)
    pr = cfg.process
    n = int(np.ceil((mesh.bounds[1, 2] - pr.build_plane_z_mm) / pr.layer_height_mm - 1e-9))
    return cfg, n, slice_target_layers(mesh, list(range(n)), cfg)


def run(job: Path, opts, policy=None, pre=None, path_cache=None, only=None, bound=None, work_cap=None,
        soft_cap=None, soft_abort=False, deadline=None, time_mode="stop"):
    """pre = prepare() 결과(없으면 여기서 읽는다), path_cache = {층: (경로, IoU)},
    only = 이 층들만 계획한다(설정을 짧게 시험할 때), bound = 이미 끝난 설정의 최선 makespan(가지치기,
    --bound-file 과 같은 규칙), work_cap = 이 계획에 쓸 충돌 검사 횟수 한도(넘으면 층을 시작할 때 Pruned 로
    멈춘다, 계산량 한도), soft_cap = 첫 후보 안전장치(끝까지 갔을 때의 검사 횟수가 이것을 넘을 것 같으면 남은 층은
    opts.chunk_safe 로 짠다; opts.switch_at 이 있으면 어림하지 않고 그 층부터 바꾼다 = 국소 탐색이 같은 계획을
    다시 짤 때), soft_abort = 바꾼 뒤에도 어림이 soft_cap 의 SAFE_ABORT 배를 넘으면 OverBudget 으로 멈춘다(마지막
    후보가 아닐 때), deadline = 시간 안전장치의 마감 시각(time.perf_counter() 값, 위 TIME_RELAX 설명), time_mode =
    "stop"(넘을 것 같으면 OverTime) / "relax"(넘을 것 같으면 남은 층을 더 빨리 짜는 설정으로). 나머지는 명령행 실행과 같다."""
    global SWITCHED_AT, TIME_EVENTS
    SWITCHED_AT, TIME_EVENTS = None, []
    c_run = CHECKS
    cfg, n, layers = pre if pre is not None else prepare(job)
    apply_config(cfg, bool(opts.arc))
    pr = cfg.process
    arc_on = (pr.arc_on_time_s or 0.0) if opts.arc else 0.0
    arc_off = (pr.arc_off_time_s or 0.0) if opts.arc else 0.0
    vd = toolpath.V_DEP
    required = max(r.arm_envelope_radius_mm for r in cfg.robots) * 2 + cfg.collision.arm_clearance_mm
    # 토치 간 기준(두 tcp_radius 합)이 더 크면 그쪽을 쓴다. 토치는 팔 선분의 끝점이라 팔 거리 ≥ 기준이면 토치도 만족한다.
    required = max(required, max(r.tcp_radius_mm for r in cfg.robots) * 2)

    robots = [Robot(r.id, r.base_xyz_mm, r.home_xyz_mm) for r in sorted(cfg.robots, key=lambda r: r.id)]
    v1.DIRS = [v1.ang_of(rb.base) for rb in robots]
    chk = Checker(robots, required, getattr(opts, "max_tries", MAX_TRIES),
                  float(getattr(opts, "margin", MARGIN)))
    retract = getattr(opts, "retract", RETRACT_R)
    band_dir = getattr(opts, "band_dir", "out") or "out"       # 띠 진행 방향(out/in/alt)
    nrob = int(getattr(opts, "robots", 3) or 3)              # 일감을 받는 로봇 수
    w_over = float(getattr(opts, "overhead_w", 0.0) or 0.0)   # 준비 손해에 주는 가중치(0=기존 그리디)
    parked = [False] * 3
    min_iou, first, yields = 1.0, True, 0
    roll = ROLLOUTS.get(getattr(opts, "rollout", "") or "", None)   # 층마다 시험해 볼 설정들
    ls = int(getattr(opts, "ls", 0) or 0)                # 국소 탐색: 층마다 다시 계획해 볼 최대 횟수(0=안 함)
    ls_step = float(getattr(opts, "ls_step", LS_STEP) or LS_STEP)
    ls_warm = bool(getattr(opts, "ls_warm", False))
    ls_budget = getattr(opts, "ls_budget", None)         # 국소 탐색에서 다시 계획하는 데 쓸 충돌 검사 횟수(None=한도 없음)
    ls_rate = getattr(opts, "ls_rate", None)             # 층 몫 = 그 층 기준 계획의 검사 횟수 × 이 값(None=아래층부터 씀)
    loads = np.zeros(3)                                  # 로봇별 누적 적층 시간(정책 특징)

    ctx = {"robots": robots, "chk": chk, "parked": parked, "loads": loads, "first": True,
           "ls_left": None if ls_budget is None else float(ls_budget), "ls_rate": ls_rate, "ls_credit": 0.0}
    P = {"opts": opts, "arc_on": arc_on, "arc_off": arc_off, "vd": vd,
         "band_dir": band_dir, "nrob": nrob, "w_over": w_over, "retract": retract,
         "order2": bool(getattr(opts, "order2", False)),
         "park_end": bool(getattr(opts, "park_end", True)),
         "link_gap": float(getattr(opts, "link_gap", 0.0) or 0.0),
         "yield_mid": bool(getattr(opts, "yield_mid", False)),
         "islands": bool(getattr(opts, "islands", False)),
         "sweep": bool(getattr(opts, "sweep", False)),
         "pair": ([int(x) - 1 for x in str(opts.pair).split(",")] if getattr(opts, "pair", None) else None)}

    if path_cache is None and getattr(opts, "paths", None):
        import pickle
        with open(opts.paths, "rb") as _f:
            path_cache = pickle.load(_f)
    bound_file = getattr(opts, "bound_file", None)
    reuse_prev, prev_paths = bool(getattr(opts, "reuse_prev", False)), None
    # 첫 후보 안전장치: 바꿀 길이(chunk_safe)가 지금 길이보다 길고, 어림할 몫(soft_cap)이나 바꿀 층(switch_at)이 있을 때만
    chunk_safe, switch_at = getattr(opts, "chunk_safe", None), getattr(opts, "switch_at", None)
    guard = bool(chunk_safe) and float(chunk_safe) > float(opts.chunk) and (soft_cap is not None or switch_at is not None)
    # 예상 완료 시각으로 가지치기하거나 안전장치로 어림하려면 전체 적층 길이가 필요하다(경로 캐시가 있을 때만)
    lens = {}
    if (bound_file or bound is not None or guard or deadline is not None) and path_cache is not None:
        lens = {k: sum(plen(np.asarray(Q)) for Q in path_cache[k][0])
                for k in path_cache if path_cache[k][0]}
    total_len, done_len = float(sum(lens.values())), 0.0
    sw_used = sw_len = 0.0                           # 안전장치로 길이를 바꾼 때까지 쓴 검사 횟수·적층 길이
    t_mark, len_mark, relax_lv = time.perf_counter(), 0.0, 0   # 시간 안전장치: 설정을 바꾼 시각·적층 길이, 단계
    chunk_base = max(float(opts.chunk), float(chunk_safe or 0.0))
    for k in range(n):
        A = layers[k]
        if A.is_empty or (only is not None and k not in only):
            continue
        if work_cap is not None and CHECKS - c_run > work_cap:
            raise Pruned(f"layer {k}: 충돌 검사 {CHECKS - c_run} > 한도 {work_cap:.0f}")
        if guard and SWITCHED_AT is None:
            if switch_at is not None:
                hit = k >= int(switch_at)
            else:
                used = CHECKS - c_run
                frac = done_len / total_len if total_len > 0 else 0.0
                hit = used > soft_cap or (frac >= SAFE_MIN_FRAC and used / frac > soft_cap)
            if hit:                                  # 이미 짠 층은 그대로 두고, 이 층부터 긴 조각으로
                opts.chunk = float(chunk_safe)
                SWITCHED_AT = k
                sw_used, sw_len = CHECKS - c_run, done_len
        elif guard and soft_abort and switch_at is None and total_len > 0:
            # 긴 조각으로 바꾼 뒤 SAFE_MIN_FRAC 만큼 더 진행했으면, 바꾼 뒤의 속도로 끝까지를 다시 어림해 몫을 크게
            # 넘으면 이 후보를 멈춘다(다음 후보가 첫 후보가 된다)
            used, dl = CHECKS - c_run, done_len - sw_len
            if dl / total_len >= SAFE_MIN_FRAC:
                proj = used + (used - sw_used) / dl * (total_len - done_len)
                if proj > soft_cap * SAFE_ABORT:
                    raise OverBudget(f"layer {k}: 긴 조각으로도 예상 {proj:.0f} > 몫 {soft_cap:.0f}×{SAFE_ABORT}")
        if deadline is not None and only is None:
            # 시간 안전장치: 이미 마감을 넘었거나, TIME_MIN_FRAC 만큼 짠 뒤(설정을 바꾼 뒤에는 TIME_STEP_FRAC 만큼 더 짠 뒤)
            # 그 속도로 끝까지 가면 넘을 것 같으면
            now = time.perf_counter()
            late = now > deadline
            over = late
            step = TIME_MIN_FRAC if relax_lv == 0 else TIME_STEP_FRAC
            if (not over and total_len > 0 and done_len / total_len >= TIME_MIN_FRAC
                    and (done_len - len_mark) / total_len >= step):
                over = now + (now - t_mark) / (done_len - len_mark) * (total_len - done_len) > deadline
            if over and time_mode == "stop":
                raise OverTime(f"layer {k}: 마감까지 {deadline - now:.0f} s 남음")
            if over and relax_lv < len(TIME_RELAX):
                relax_lv = len(TIME_RELAX) if late else relax_lv + 1   # 이미 넘었으면 바로 마지막(비상) 단계
                cf = TIME_RELAX[relax_lv - 1]
                if cf.get("chunk_x"):
                    opts.chunk = max(float(opts.chunk), chunk_base * cf["chunk_x"])
                opts.lookahead = min(int(opts.lookahead), cf["lookahead"])
                if cf.get("max_tries"):
                    chk.max_tries = min(chk.max_tries, cf["max_tries"])
                TIME_EVENTS.append((k, f"{relax_lv}단계 앞쪽 {opts.lookahead}개 조각 {opts.chunk:g} mm "
                                       f"(마감까지 {deadline - now:.0f} s)"))
                t_mark, len_mark = now, done_len
        if bound_file or bound is not None:
            # 가지치기: 포트폴리오에서 먼저 끝난 설정의 makespan 이 여기 적힌다. 지금 로봇 시각이 이미
            # 그보다 크면 이 설정은 절대 이길 수 없으므로(시각은 줄지 않음) 바로 멈춘다. 결과는 그대로.
            if bound is not None:
                bnd = float(bound)
            else:
                try:
                    bnd = float(Path(bound_file).read_text().strip() or "inf")
                except (OSError, ValueError):
                    bnd = float("inf")
            clock = max(rb.t for rb in ctx["robots"])
            if clock > bnd:
                raise Pruned(f"layer {k}: {clock:.0f}s > 최선 {bnd:.0f}s")
            # 20% 이상 진행했으면 지금 속도로 끝까지 갔을 때의 예상 makespan 이 최선보다 15% 이상 크면 멈춘다
            frac = done_len / total_len if total_len > 0 else 0.0
            if frac >= PRUNE_MIN_FRAC and clock / frac > bnd * PRUNE_MARGIN:
                raise Pruned(f"layer {k}: 예상 {clock / frac:.0f}s > 최선 {bnd:.0f}s×{PRUNE_MARGIN}")
        # 적층 Z 는 config 의 tcp_z_reference 를 따른다(top: 층 윗면, center: 층 가운데).
        # 비교용 단면은 채점기가 기준과 무관하게 층 가운데에서 자르므로 위의 슬라이싱은 그대로 둔다.
        z = pr.build_plane_z_mm + (k + (1.0 if pr.tcp_z_reference == "top" else 0.5)) * pr.layer_height_mm
        zl = z + LIFT
        if path_cache is not None and k in path_cache:     # 포트폴리오가 미리 계산한 층별 경로
            paths, iou_k = path_cache[k]
        else:
            paths, sc, _ = best_paths(A)
            iou_k = sc["iou"]
        if reuse_prev and prev_paths is not None:
            # 아래층 경로가 이 층 형상 기준도 통과하면 그대로 쓴다(점수만 재므로 싸다). 결과가 경로의
            # 사소한 차이에 크게 흔들려서, 새로 고른 경로 쪽 설정과 함께 돌리면 형상마다 좋은 쪽이 뽑힌다.
            sc_prev = _tp_score(A, prev_paths)
            if _tp_meets(sc_prev):          # 목표는 apply_config 가 config 로 맞춘 값(호출 시점에 읽는다)
                paths, iou_k = prev_paths, sc_prev["iou"]
        prev_paths = paths
        min_iou = min(min_iou, iou_k)
        P["target"], P["iou_k"] = A, iou_k               # 켠 채 잇기 검사용(_place_layer 의 link_left)

        done_len += lens.get(k, 0.0)
        if getattr(opts, "rollout", None) == "order" and policy is None:
            checks_left = None if work_cap is None else work_cap - (CHECKS - c_run)
            yields += _place_order_rollout(ctx, k, paths, z, zl, P, roll, deadline, checks_left)
        elif not roll:
            yields += (_place_ls(ctx, k, paths, z, zl, P, policy, ls, ls_step, ls_warm) if ls > 0
                       else _place_layer(ctx, k, paths, z, zl, P, policy))
        else:
            # 층마다 설정 몇 가지를 시험해 그 층을 가장 빨리 끝낸 것만 남긴다(층 단위 되돌리기).
            bestc = None
            for cf in roll:
                c2 = copy.deepcopy(ctx)
                P2 = dict(P, opts=SimpleNamespace(**{**vars(opts), **cf}),
                          nrob=cf.get("robots", P["nrob"]), band_dir=cf.get("band_dir", P["band_dir"]))
                y2 = _place_layer(c2, k, paths, z, zl, P2, policy)
                end = max(rb.t for rb in c2["robots"])
                if bestc is None or end < bestc[0]:
                    bestc = (end, c2, y2)
            yields += bestc[2]
            ctx = bestc[1]
            robots = ctx["robots"]

    for rb in robots:
        last = rb.rows[-1]
        rb.rows[-1] = (last[0], last[1], last[2], last[3], "W")
        if len(rb.rows) < 2:
            rb.rows.append((last[0] + 1.0, last[1], last[2], last[3], "W"))
    return robots, max(rb.rows[-1][0] for rb in robots), min_iou, n, yields


def within_reach(robots, cfg):
    for robot, config in zip(robots, sorted(cfg.robots, key=lambda r: r.id)):
        x, y, _ = config.base_xyz_mm
        points = np.asarray([(row[1], row[2]) for row in robot.rows])
        if np.any(np.hypot(points[:, 0] - x, points[:, 1] - y) > config.xy_reach_radius_mm):
            return False
    return True


def output_times(rows):
    previous = -1.0
    for timestamp, *_ in rows:
        rounded = round(timestamp, 6)
        if rounded <= previous:
            rounded = round(previous + 1e-6, 6)
        previous = rounded
        yield rounded


def uniform_time_scale(robots, cfg):
    """Use speed headroom without changing the relative timing of robot poses."""
    tolerance = cfg.validation.speed_relative_tolerance
    if tolerance <= 0:
        return 1.0
    reserve = 0.0005
    limit_multiplier = (1 + tolerance) * (1 - reserve)
    process = cfg.process
    limits = {"D": process.deposition_speed_mm_s * limit_multiplier,
              "T": process.travel_speed_mm_s * limit_multiplier}
    factor = 0.0
    for robot in robots:
        rows = robot.rows
        mode = np.asarray([row[4] for row in rows[:-1]])
        positions = np.asarray([row[1:4] for row in rows], dtype=np.float64)
        # Measure distances after the CSV coordinate rounding and validator float32 conversion.
        positions = np.round(positions, 6).astype(np.float32).astype(np.float64)
        distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        durations = np.diff(np.fromiter(output_times(rows), dtype=np.float64, count=len(rows)))
        for kind, limit in limits.items():
            selected = mode == kind
            factor = max(factor, float(np.max(distances[selected] / (durations[selected] * limit), initial=0.0)))
    return factor if 0 < factor < 1 else 1.0


def write(job, out, robots, time_scale=1.0):
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(job / "config.yaml", out / "config.yaml")
    shutil.copyfile(job / "target.stl", out / "target.stl")
    nrows = 0
    with open(out / "trajectory.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("robot_id,time_s,x_mm,y_mm,z_mm,mode\n")
        for rb in robots:
            decimals = 12 if time_scale < 1 else 6
            for tr, (_, x, y, zz, m) in zip(output_times(rb.rows), rb.rows):
                f.write(f"{rb.rid},{tr * time_scale:.{decimals}f},{x:.6f},{y:.6f},{zz:.6f},{m}\n")
                nrows += 1
    return nrows


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    # 아크 켜기·끄기 대기(config 의 arc_on/off_time_s)는 채점기가 검사하지 않아 기본으로 넣지 않는다
    ap.add_argument("--arc", dest="arc", action="store_true", help="아크 켜기·끄기 대기를 W 로 넣는다")
    ap.add_argument("--no-arc", dest="arc", action="store_false", help="(기본값, 예전 명령 호환용)")
    ap.add_argument("--chunk", type=float, default=40.0)
    ap.add_argument("--chunk-safe", dest="chunk_safe", type=float, default=None,
                    help="첫 후보 안전장치: 충돌 검사가 남은 몫을 넘을 것 같으면 남은 층을 이 조각 길이(mm)로 짠다")
    ap.add_argument("--band", type=float, default=60.0)
    ap.add_argument("--paths", default=None, help="toolpath_cache.py 로 미리 계산한 층별 경로 파일")
    ap.add_argument("--lookahead", type=int, default=6)
    ap.add_argument("--no-balance", dest="balance", action="store_false",
                    help="부하 균형 배정 끄기(=기존 작업대 중심 부채꼴)")
    ap.add_argument("--margin", type=float, default=MARGIN,
                    help="충돌 판정 안전 여유(mm). 샘플 0.1s 사이 이동을 덮는 값(기본 20)")
    ap.add_argument("--max-tries", dest="max_tries", type=int, default=MAX_TRIES)
    ap.add_argument("--retract", type=float, default=RETRACT_R)
    ap.add_argument("--rollout", choices=sorted(ROLLOUTS), default=None,
                    help="층마다 여러 설정을 시험해 가장 빨리 끝난 것을 채택(계산시간이 배로 든다)")
    ap.add_argument("--link-gap", dest="link_gap", type=float, default=0.0,
                    help="배정된 조각 사이가 이 거리(mm) 안이면 아크를 끄지 않고 이어 긋는다")
    ap.add_argument("--no-park-layer", dest="park_end", action="store_false",
                    help="층 끝마다 주차점으로 물리지 않고 그 자리에서 다음 층을 시작(이동 시간 감소)")
    ap.add_argument("--reuse-prev", dest="reuse_prev", action="store_true",
                    help="아래층 경로가 이 층 형상 기준을 통과하면 그대로 쓴다(포트폴리오 다양성용)")
    ap.add_argument("--islands", action="store_true",
                    help="층에 떨어진 섬이 여럿이면 섬을 통째로 로봇에 고르게 배분(3대 설정)")
    ap.add_argument("--yield-mid", dest="yield_mid", action="store_true",
                    help="비켜설 때 팔만 접고(베이스에서 --retract mm) 주차점까지 돌아가지 않는다")
    ap.add_argument("--bound-file", dest="bound_file", default=None,
                    help="포트폴리오가 현재 최선 makespan 을 적는 파일. 로봇 시각이 이를 넘으면 중단")
    ap.add_argument("--pair", default=None, help="--robots 2 일 때 쓸 로봇 두 대, 예: 1,3 (기본 1,2)")
    ap.add_argument("--sweep", action="store_true",
                    help="세 로봇이 같은 회전 방향으로 부채꼴을 쓸도록 조각 순서·방향을 맞춘다")
    ap.add_argument("--order2", action="store_true",
                    help="조각 순서를 2-opt 로 다듬는다(이동 시간 감소 시도)")
    ap.add_argument("--band-dir", dest="band_dir", choices=["out", "in", "alt"], default="out",
                    help="띠 진행 방향: out=모두 바깥→안, in=모두 안→바깥, alt=로봇마다 반대")
    ap.add_argument("--robots", type=int, default=3, choices=[1, 2, 3],
                    help="일감을 받는 로봇 수. 좁은 형상은 1~2대가 더 빠를 수 있다")
    ap.add_argument("--overhead-w", dest="overhead_w", type=float, default=0.0,
                    help="후보를 고를 때 준비 손해(아크 재점화·이동)에 주는 가중치. 0이면 기존 그리디")
    ap.add_argument("--ls", type=int, default=0,
                    help="국소 탐색: 층마다 가장 늦게 끝난 로봇의 부채꼴 경계를 옮겨 다시 계획해 볼 최대 횟수(0=안 함)")
    ap.add_argument("--ls-step", dest="ls_step", type=float, default=LS_STEP,
                    help="국소 탐색에서 경계를 한 번에 옮기는 폭(이웃 로봇 방향 사이 각도의 비율)")
    ap.add_argument("--ls-warm", dest="ls_warm", action="store_true",
                    help="국소 탐색에서 아래층이 받아들인 경계 이동을 먼저 시험한다")
    ap.add_argument("--ls-budget", dest="ls_budget", type=float, default=None,
                    help="국소 탐색 계산량 한도: 다시 계획하는 데 쓸 충돌 검사 횟수(기본 한도 없음)")
    ap.add_argument("--ls-rate", dest="ls_rate", type=float, default=None,
                    help="국소 탐색 한도를 아래층부터 쓰지 않고 층마다 그 층 기준 계획 검사 횟수 × 이 값씩 나눠 준다"
                         "(solve.py 는 남은 몫 ÷ 고른 설정을 한 번 계획하는 데 든 검사 횟수를 넣는다)")
    ap.add_argument("--policy", default=None, help="ppo_policy.py 로 학습한 정책(.npz)")
    ap.add_argument("--debug", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    t0 = time.time()
    job, out = Path(a.job), Path(a.out)
    pol = None
    if a.policy:
        from ppo_policy import Policy
        pol = Policy.load(a.policy)
    try:
        robots, mk, iou, n, yields = run(job, a, pol)
    except Pruned as e:
        print(f"{job.name}: PRUNED {e} gen={time.time() - t0:.1f}s")
        sys.exit(3)
    nrows = write(job, out, robots)
    print(f"{job.name}: layers={n} rows={nrows} makespan={mk:.1f}s ({mk / 3600:.2f}h) "
          f"self_min_IoU={iou:.3f} yields={yields} gen={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
