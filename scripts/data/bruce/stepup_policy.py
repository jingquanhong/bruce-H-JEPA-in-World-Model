"""Policy adapter matching StepUpEnv observation schema exactly.

Runs a trained ActorCritic checkpoint on live observations with the same
torque controller used in training. No floating-base / external forces.
"""
from pathlib import Path
import numpy as np
import torch
import bruce_env as be
import bruce_expert as bx
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
from standing_wbc import WholeBodyController
from train_stepup_ppo import ActorCritic


def inverse_rotate_np(q, v):
    """把世界系向量 v 用四元数 q (wxyz) 逆旋转到机体系。"""
    q = np.asarray(q, dtype=float)
    xyz = q[1:]
    uv = np.cross(xyz, v)
    return v - 2*(q[0]*uv - np.cross(xyz, uv))


class StepUpPolicy:
    def __init__(self, initial, *, checkpoint, height, front, depth,
                 stochastic=False, seed=0, **kwargs):
        torch.set_num_threads(1)
        self.checkpoint = Path(checkpoint).resolve()
        payload = torch.load(self.checkpoint, map_location='cpu', weights_only=False)
        if payload['obs_dim'] != 72:
            raise ValueError(f"Unexpected obs_dim {payload['obs_dim']}")
        self.model = ActorCritic(72)
        self.model.load_state_dict(payload['model'])
        self.model.eval()
        self.height = float(height)
        self.front = float(front)
        self.depth = float(depth)
        self.row = np.asarray(initial, dtype=float)
        self.nominal = self.row[6:].copy()
        # controllers (same as env)
        state = dict(base_pos=self.row[:3], base_quat=np.array([1., 0, 0, 0]),
                     base_vel=np.zeros(3), base_ang=np.zeros(3),
                     dof_pos=np.r_[self.row[:6], self.row[6:]], dof_vel=np.zeros(22))
        self.support = WholeBodyController(self.row)
        self.support.command(state, self.row)
        self.ff = np.asarray(self.support.full_command, dtype=float)
        self.scales = np.array([.15, .65, .35, .8, .55]*2)
        self.kp = np.r_[np.full(10, 50.), np.full(6, 15.)]
        self.kd = np.r_[np.full(10, 1.5), np.full(6, .6)]
        import xml.etree.ElementTree as ET
        names = [n for n, s in sorted(bx._ROW_SLOT.items(), key=lambda it: it[1])]
        xml = ET.parse(be.DEFAULT_URDF).getroot()
        byname = {j.get('name'): j for j in xml.findall('joint')}
        self.lower = np.array([float(byname[n].find('limit').get('lower')) for n in names])
        self.upper = np.array([float(byname[n].find('limit').get('upper')) for n in names])
        self.action = np.zeros(10, dtype=np.float32)
        self.target = self.nominal.copy()
        self.last_tick = -1
        self.stochastic = stochastic
        self.rng = np.random.default_rng(seed)
        self.debug = {}

    def _obs(self, scene, state, t):
        qpos = state['qpos'] if 'qpos' in state else None
        pos = np.asarray(state['base_pos'])
        quat = np.asarray(state['base_quat'])
        q = np.asarray(state['dof_pos'])[6:]
        dq = np.asarray(state['dof_vel'])[6:]
        vel = np.asarray(state['base_vel'])
        ang = np.asarray(state['base_ang'])
        foot = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
        foot_ids = [scene.link_index[n] for n in be.ANKLE_LINKS]
        fv = be.to_np(scene.robot.get_links_vel(links_idx_local=foot_ids, relative=False))
        force = be.to_np(scene.robot.get_links_net_contact_force())[foot_ids]
        contact = force[:, 2] > 3.
        elapsed = int(round(t / .02))
        phase = elapsed * .02 * 2*np.pi*1.5
        goal = np.array([self.front-pos[0], self.height, self.front+self.depth/2-pos[0]])
        obs = np.r_[quat, pos[2:3], inverse_rotate_np(quat, vel),
                    inverse_rotate_np(quat, ang)*.25, q-self.nominal, dq*.1,
                    (foot-pos[None, :]).reshape(6), fv.reshape(6)*.5,
                    contact.astype(float), goal, self.action,
                    np.sin(phase), np.cos(phase)].astype(np.float32)
        assert obs.shape == (72,), obs.shape
        return np.clip(obs, -20, 20)

    def command(self, scene, t, state):
        tick = int(round(t/.005))
        if tick % 4 == 0 and tick != self.last_tick:
            obs = self._obs(scene, state, t)
            with torch.no_grad():
                dist = self.model.distribution(torch.tensor(obs)[None])
                action = dist.mean[0].numpy()
                if self.stochastic:
                    action = action + dist.scale[0].numpy()*self.rng.standard_normal(10)
            self.action = (.5*self.action + .5*np.clip(action, -2, 2)).astype(np.float32)
            self.target = self.nominal.copy()
            self.target[:10] += self.action*self.scales
            self.target = np.clip(self.target, self.lower+.01, self.upper-.01)
            self.last_tick = tick
        tau = self.ff + self.kp*(self.target - state['dof_pos'][6:]) - self.kd*state['dof_vel'][6:]
        legs = np.clip(tau[:10], -10.5, 10.5)
        motors = np.r_[legs[:5]@BEAR_TO_JOINT_RIGHT.T, legs[5:]@BEAR_TO_JOINT_LEFT.T]
        peak = np.max(np.abs(motors))
        legs *= min(1., 10.46/(peak+1e-6))
        cmd = np.r_[legs, np.clip(tau[10:], -1, 1)]
        self.debug['action'] = self.action.copy()
        return cmd
