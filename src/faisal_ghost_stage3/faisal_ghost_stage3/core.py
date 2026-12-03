"""ROS-independent local planner and sensor-generated practice path.

All coordinates in LearnedLap come from live odometry. Nothing in this module
identifies a circuit. Geometric constants describe the F1TENTH vehicle.
"""
import math
import os
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


WHEELBASE = 0.33
LIDAR_OFFSET = 0.275
MAX_STEER = 0.4189


def wrap(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


class LearnedLap:
    def __init__(self, points):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or not 50 <= len(p) <= 20000:
            raise ValueError('Invalid learned path shape')
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite learned path')
        if np.linalg.norm(p[-1] - p[0]) > 2.0:
            raise ValueError('Practice path is not closed')
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.03]]
        lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        if lengths.max() > 2.0 or lengths.sum() < 20:
            raise ValueError('Practice path has a discontinuity')
        cumulative = np.r_[0.0, np.cumsum(lengths)]
        self.length = float(cumulative[-1])
        n = max(100, int(self.length / 0.2))
        self.ds = self.length / n
        stations = np.arange(n) * self.ds
        closed = np.vstack([p, p[0]])
        self.points = np.column_stack([np.interp(stations, cumulative, closed[:, i]) for i in range(2)])
        # Smooth only a few centimetres of odometry jitter, not whole corners.
        self.points = (np.roll(self.points, 1, axis=0) + 2 * self.points + np.roll(self.points, -1, axis=0)) / 4
        a = self.points - np.roll(self.points, 3, axis=0)
        b = np.roll(self.points, -3, axis=0) - self.points
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        self.curvature = 2 * cross / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1), 1e-6)
        self.tree = cKDTree(self.points)
        self.index = None

    def guide(self, pose, speed):
        x, y, yaw = pose
        if self.index is None:
            _, idx = self.tree.query([x, y])
        else:
            window = (self.index + np.arange(-10, max(35, int((speed + 2) / self.ds)))) % len(self.points)
            idx = int(window[np.argmin(np.linalg.norm(self.points[window] - [x, y], axis=1))])
        self.index = int(idx)
        error = float(np.linalg.norm(self.points[idx] - [x, y]))
        lookahead = float(np.clip(0.9 + 0.30 * speed, 1.0, 3.0))
        target = self.points[(idx + int(lookahead / self.ds)) % len(self.points)] - [x, y]
        lateral = -math.sin(yaw) * target[0] + math.cos(yaw) * target[1]
        steer = math.atan(WHEELBASE * 2 * lateral / max(float(target @ target), 0.25))
        preview = (idx + np.arange(max(10, int((speed * speed / 5 + 4) / self.ds)))) % len(self.points)
        caps = np.sqrt(3.0 / np.maximum(np.abs(self.curvature[preview]), 0.015))
        caps = np.sqrt(caps * caps + 2 * 2.5 * np.arange(len(preview)) * self.ds)
        return float(np.clip(steer, -MAX_STEER, MAX_STEER)), float(caps.min()), error


class PracticeMemory:
    """Atomic, bounded writes; never creates data in race or default mode."""
    def __init__(self, mode=None, data_dir=None):
        self.practice = (mode if mode is not None else os.environ.get('F1TENTH_MODE', 'race')) == 'practice'
        directory = data_dir if data_dir is not None else os.environ.get('F1TENTH_DATA_DIR', '')
        # No mode means race-empty, even if a stale DATA_DIR variable is present.
        enabled = mode is not None or bool(os.environ.get('F1TENTH_MODE'))
        self.directory = Path(directory) if directory and enabled else None
        self.points = []
        self.recording = False
        self.completed = False
        self.tainted = False
        self.last_checkpoint = 0.0
        self.saved = False
        self.last_error = ''

    def load(self):
        if self.practice or self.directory is None:
            return None
        try:
            path = self.directory / 'learned_lap.npz'
            if path.stat().st_size > 2_000_000:
                return None
            with np.load(path, allow_pickle=False) as data:
                if int(data['schema']) != 1 or not bool(data['complete']):
                    return None
                return LearnedLap(data['points'])
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    def begin(self):
        if self.practice and not self.recording:
            self.points = []
            self.recording = True
            self.tainted = False

    def observe(self, pose, now):
        if not self.practice or not self.recording:
            return
        xy = np.asarray(pose[:2], dtype=float)
        if not np.isfinite(xy).all():
            return
        distance = np.linalg.norm(xy - self.points[-1]) if self.points else 1.0
        if self.points and distance > 2.0:
            self.tainted = True
        if distance >= 0.15 and len(self.points) < 20000:
            self.points.append(xy.copy())
        if now - self.last_checkpoint > 3 and len(self.points) >= 20:
            self.save(False)
            self.last_checkpoint = now

    def finish(self):
        if not self.practice or not self.recording:
            return
        if not self.tainted:
            try:
                LearnedLap(self.points)
                self.save(True)
            except ValueError:
                pass
        self.recording = False

    def save(self, complete):
        if not self.practice or self.directory is None:
            return
        # Keep a known complete lap if a later practice lap is interrupted.
        name = 'learned_lap.npz' if complete else 'partial_lap.npz'
        temporary = self.directory / (name + '.tmp')
        try:
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, schema=np.array(1), complete=np.array(complete), points=np.asarray(self.points))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.directory / name)
            if complete:
                self.saved = True
        except OSError as exc:
            self.last_error = str(exc)


class LocalPlanner:
    """Score feasible Ackermann arcs directly against current LiDAR endpoints."""
    def __init__(self, max_speed=5.0):
        self.lateral_budget=2.6;self.braking_budget=2.5;self.acceleration_budget=2.5
        self.progress_horizon=8.;self.goal_weight=2.
        self.max_speed = float(max_speed)
        self.steering = 0.0
        self.command_speed = 0.0
        self.steers = np.unique(np.r_[np.linspace(-MAX_STEER, MAX_STEER, 41), np.linspace(-.12,.12,41)])
        self.distances = np.arange(0.25, 15.01, 0.25)

    def step(self, ranges, angle_min, angle_increment, range_max, speed, dt=0.04, preferred=None, speed_cap=None):
        raw = np.asarray(ranges, dtype=float)
        if len(raw) < 30 or not np.isfinite([angle_min, angle_increment, range_max, speed]).all() or angle_increment == 0 or range_max < 0.5:
            self.command_speed = 0.0
            return 0.0, 0.0, 'invalid_scan'
        angles = angle_min + np.arange(len(raw)) * angle_increment
        valid = np.isfinite(raw) & (raw > 0.03)
        valid |= np.isposinf(raw)
        front = np.abs(angles) < 1.55
        if np.count_nonzero(front) < 20 or np.mean(valid[front]) < 0.8:
            self.command_speed = 0.0
            return 0.0, 0.0, 'invalid_scan'
        r = np.clip(np.nan_to_num(raw, nan=0.05, posinf=range_max, neginf=0.05), 0.05, range_max)
        # Keep endpoints from all directions, including side/rear-quarter returns.
        hit = r < range_max * 0.995
        points = np.column_stack([r[hit] * np.cos(angles[hit]) + LIDAR_OFFSET, r[hit] * np.sin(angles[hit])])
        # Invalid beams are obstacles, rather than invented clear space.
        if not len(points):
            points = np.array([[2 * range_max, 0.0]])
        tree = cKDTree(points)
        candidates = self.steers
        if preferred is not None:
            candidates = np.unique(np.r_[candidates, np.clip(preferred, -MAX_STEER, MAX_STEER)])
        k = np.tan(candidates) / WHEELBASE
        s = self.distances[None, :]
        yaw = k[:, None] * s
        safe_k = np.where(np.abs(k) < 1e-9, 1e-9, k)[:, None]
        px, py = s * np.sinc(yaw / np.pi), (1 - np.cos(yaw)) / safe_k
        # Two circles cover the chassis without the excessive width of one circle.
        centers = np.stack([np.stack([px + offset * np.cos(yaw), py + offset * np.sin(yaw)], axis=-1) for offset in (0.02, 0.26)], axis=-2)
        d, _ = tree.query(centers.reshape(-1, 2))
        clearance = d.reshape(len(k), -1, 2).min(axis=-1) - 0.24
        blocked = (clearance < 0.06) | (np.abs(yaw) > 1.65) | (s > max(0.25, range_max - 0.5))
        first = np.argmax(blocked, axis=1)
        free = np.where(blocked.any(axis=1), self.distances[first] - 0.25, self.distances[-1])
        # Find an open direction, with angular inflation at range discontinuities.
        inflated = np.minimum(r.copy(), 10.0)
        for i in np.flatnonzero((r < 10) & (np.abs(angles) < 1.8))[::3]:
            width = int(math.atan2(0.38, max(r[i], 0.1)) / abs(angle_increment))
            lo, hi = max(0, i - width), min(len(r), i + width + 1)
            inflated[lo:hi] = np.minimum(inflated[lo:hi], r[i])
        desirability = inflated * np.maximum(np.cos(angles), 0.0) ** 0.6
        desirability[~front] = 0
        peak = int(np.argmax(desirability))
        lo, hi = peak, peak
        while lo > 0 and desirability[lo - 1] > 0.9 * desirability[peak]:
            lo -= 1
        while hi + 1 < len(r) and desirability[hi + 1] > 0.9 * desirability[peak]:
            hi += 1
        goal = float(np.mean(angles[lo:hi + 1]))
        aim_distance = np.minimum(free, 3.0)
        aim_yaw = 0.5 * k * aim_distance
        score = np.minimum(free, self.progress_horizon) - self.goal_weight * np.abs(aim_yaw - goal) - 0.5 * np.abs(candidates - self.steering)
        near_clearance = np.min(clearance[:, :8], axis=1)
        score += np.clip(near_clearance, -1, 0.7)
        if preferred is not None:
            score -= 5.0 * np.abs(candidates - preferred)
        best = int(np.argmax(score))
        desired = float(candidates[best])
        dt = float(np.clip(dt, 0.005, 0.1))
        steer = float(np.clip(desired, self.steering - 1.5 * dt, self.steering + 1.5 * dt))
        # Evaluate the actually rate-limited steering too, not only the winner.
        actual = int(np.argmin(np.abs(candidates - steer)))
        available = min(float(free[best]), float(free[actual]))
        # v*reaction + v^2/(2*braking) fits the verified free arc distance.
        braking, reaction = self.braking_budget, 0.25
        distance = max(0.0, available - 0.55)
        stop_cap = max(0.0, -braking * reaction + math.sqrt((braking * reaction) ** 2 + 2 * braking * distance))
        curve_cap = math.sqrt(self.lateral_budget / max(abs(math.tan(desired) / WHEELBASE), abs(math.tan(steer) / WHEELBASE), 0.015))
        target_speed = min(self.max_speed, stop_cap, curve_cap, speed_cap if speed_cap is not None else self.max_speed)
        if available < 0.6:
            target_speed = 0.0
        self.command_speed = min(target_speed, self.command_speed + self.acceleration_budget * dt)
        self.steering = steer
        self.debug = dict(free=available, desired=desired, goal=goal, stop_cap=stop_cap, curve_cap=curve_cap)
        self.context = dict(tree=tree, target_speed=target_speed, free=free, candidates=candidates,
                            score=score, clearance=clearance, points=points)
        return steer, float(self.command_speed), 'learned' if preferred is not None else 'reactive'
