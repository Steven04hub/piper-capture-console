"""Forward kinematics and link6 Jacobian using Gamepad_PiPER's URDF (metres, radians)."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np

URDF = Path(__file__).resolve().parents[1] / 'third_party/gamepad_piper/piper.urdf'


def rotation(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x,y,z = axis
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3) + math.sin(angle)*cross + (1-math.cos(angle))*(cross@cross)


class PiperKinematics:
    def __init__(self, limits_deg, urdf=URDF):
        root = ET.parse(urdf).getroot()
        self.origins, self.axes = [], []
        urdf_limits = []
        parent = 'base_link'
        for i in range(1,7):
            joint = root.find(f"joint[@name='joint{i}']")
            if joint is None or joint.get('type') != 'revolute' or joint.find('parent').get('link') != parent:
                raise ValueError('Expected a six-joint PiPER base_link -> link6 chain')
            parent = joint.find('child').get('link')
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz','0 0 0'), sep=' ')
            rpy = np.fromstring(origin.get('rpy','0 0 0'), sep=' ')
            t = np.eye(4)
            t[:3,3] = xyz
            t[:3,:3] = rotation([0,0,1],rpy[2]) @ rotation([0,1,0],rpy[1]) @ rotation([1,0,0],rpy[0])
            self.origins.append(t)
            self.axes.append(np.fromstring(joint.find('axis').get('xyz'),sep=' '))
            limit = joint.find('limit')
            urdf_limits.append([float(limit.get('lower')), float(limit.get('upper'))])
        bounds = np.radians(np.asarray(limits_deg, float))
        if bounds.shape != (6,2) or not np.isfinite(bounds).all():
            raise ValueError('Six finite joint limit pairs required')
        self.low = np.maximum(bounds[:,0], np.array(urdf_limits)[:,0])
        self.high = np.minimum(bounds[:,1], np.array(urdf_limits)[:,1])
        if np.any(self.low >= self.high):
            raise ValueError('Configured and URDF joint limits do not intersect')

    def forward(self, q, *, jacobian=False):
        q = np.asarray(q,float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Six finite radians required')
        t = np.eye(4)
        positions, axes = [], []
        for origin, axis, angle in zip(self.origins,self.axes,q):
            t = t @ origin
            positions.append(t[:3,3].copy())
            axes.append(t[:3,:3] @ axis)
            move = np.eye(4)
            move[:3,:3] = rotation(axis,angle)
            t = t @ move
        if not jacobian:
            return t
        j = np.zeros((6,6))
        for i,(point,axis) in enumerate(zip(positions,axes)):
            j[:3,i] = np.cross(axis,t[:3,3]-point)
            j[3:,i] = axis
        return t,j
