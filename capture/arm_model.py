"""Self-collision checks for the source PiPER URDF and its allowed link pairs."""
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import fcl
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).with_name("piper_ws")
MODEL = ROOT / "third_party/gamepad_piper"
CLEARANCE = .010


def transform(origin):
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = xyz
    return result


class ArmGeometry:
    def __init__(self):
        tree = ET.parse(MODEL / "piper.urdf").getroot()
        hashes = json.loads((ROOT / "servo_bridge/mesh_manifest.json").read_text(encoding="utf-8"))["sha256"]
        self.parts = {}
        for link in tree.findall("link"):
            c = link.find("collision")
            if c is None:
                continue
            mesh = c.find("geometry/mesh")
            path = MODEL / "meshes" / Path(mesh.get("filename")).name
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
                raise ValueError(f"碰撞模型校验失败：{path.name}")
            shape = trimesh.load_mesh(path, process=False)
            verts = np.asarray(shape.vertices) * np.fromstring(mesh.get("scale","1 1 1"), sep=" ")
            bv = fcl.BVHModel()
            bv.beginModel(len(verts), len(shape.faces))
            bv.addSubModel(verts, np.asarray(shape.faces))
            bv.endModel()
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            self.parts[link.get("name")] = (fcl.CollisionObject(bv), transform(c.find("origin")),
                                            (lo+hi)/2, (hi-lo)/2)
        self.joints = []
        for j in tree.findall("joint"):
            jt = j.get("type")
            axis = None if jt == "fixed" else np.fromstring(j.find("axis").get("xyz"), sep=" ")
            self.joints.append((j.find("parent").get("link"), j.find("child").get("link"),
                                j.get("name"), jt, transform(j.find("origin")), axis))
        allowed = {frozenset((e.get("link1"),e.get("link2"))) for e in
                   ET.parse(ROOT / "servo_bridge/piper.srdf").getroot().findall("disable_collisions")}
        self.pairs = [pair for pair in itertools.combinations(self.parts, 2) if frozenset(pair) not in allowed]
        self.request = fcl.DistanceRequest()

    def distances(self, q, width):
        if not np.isfinite(width) or not -.001 <= width <= .071:
            raise ValueError("夹爪宽度超出碰撞模型范围")
        half = np.clip(width, 0., .07) / 2
        values = dict(zip(("joint1","joint2","joint3","joint4","joint5","joint6","joint7","joint8"),
                          (*q,half,-half)))
        frames = {"world":np.eye(4)}
        for parent, child, name, jt, origin, axis in self.joints:
            if parent not in frames:
                if frames.keys() == {"world"}: frames[parent] = np.eye(4)
                else: raise ValueError("碰撞模型关节顺序错误")
            t = frames[parent] @ origin
            if jt == "revolute":
                t[:3,:3] = t[:3,:3] @ Rotation.from_rotvec(axis*values[name]).as_matrix()
            elif jt == "prismatic":
                t[:3,3] += t[:3,:3] @ (axis*values[name])
            frames[child] = t
        boxes = {}
        for name,(obj,origin,center,half_size) in self.parts.items():
            t = frames[name] @ origin
            rot, pos = t[:3,:3], t[:3,3]
            obj.setTransform(fcl.Transform(rot,pos))
            boxes[name] = (rot @ center + pos, np.abs(rot) @ half_size)
        near = {}
        for a,b in self.pairs:
            ca,ha = boxes[a]
            cb,hb = boxes[b]
            if np.any(np.abs(ca-cb)-ha-hb >= CLEARANCE):
                continue
            dist = fcl.distance(self.parts[a][0],self.parts[b][0],self.request,fcl.DistanceResult())
            if not np.isfinite(dist):
                raise ValueError("碰撞距离无效")
            if dist < CLEARANCE:
                near[a,b] = dist
        return near

    def check_path(self, start, target, width, target_width=None):
        target_width = width if target_width is None else target_width
        start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
        if any(q.shape != (6,) or not np.isfinite(q).all() for q in (start, target)):
            raise ValueError("碰撞检查需要六个有效关节角")
        if not all(np.isfinite(w) and -.001 <= w <= .071 for w in (width, target_width)):
            raise ValueError("夹爪宽度超出碰撞模型范围")
        span = np.max(np.abs(target - start))
        n = max(1, int(np.ceil(span/np.deg2rad(1))), int(np.ceil(abs(target_width-width)/.003)))
        previous = self.distances(start,width)
        for ratio in np.arange(1,n+1)/n:
            q = start + (target-start)*ratio
            gaps = self.distances(q,width+(target_width-width)*ratio)
            for pair, gap in gaps.items():
                if gap <= 0 or gap < previous.get(pair,CLEARANCE) - 1e-8:
                    return f"自碰撞余量受限：{pair[0]} / {pair[1]}"
            previous = gaps
        return ""


# Accessed only by the single CAN worker (including the explicit start-pose action).
@lru_cache(maxsize=1)
def arm_geometry():
    return ArmGeometry()
