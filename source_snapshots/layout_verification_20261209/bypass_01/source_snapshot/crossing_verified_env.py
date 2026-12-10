"""Free-base, armless BRUCE crossing task. No reset/teleport inside step().

All control is leg torque; root coordinates are written only in reset().
The full ankle collision meshes (not just link origins) define foot bounds.
"""
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import trimesh

from rl_crossing_noarm_env import CrossingEnvNoArm, NOARM_URDF, NJ


def rotate(q, p):
    v = q[..., 1:]
    uv = torch.cross(v, p, dim=-1)
    return p + 2 * (q[..., :1] * uv + torch.cross(v, uv, dim=-1))


def foot_corners():
    """Conservative local AABBs of every collision primitive on each foot."""
    root = ET.parse(NOARM_URDF).getroot()
    result = []
    for side in ('r', 'l'):
        link = root.find(f"link[@name='ankle_pitch_link_{side}']")
        points = []
        for c in link.findall('collision'):
            mesh = c.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Foot primitive not supported; audit geometry first')
            p = np.asarray(trimesh.load(Path(NOARM_URDF).parent / mesh.get('filename')).vertices)
            p = p * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            origin = c.find('origin')
            if origin is not None:
                import pinocchio as pin
                R = pin.rpy.rpyToMatrix(np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
                p = p @ R.T + np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            points.append(p)
        p = np.concatenate(points)
        result.append(np.array(list(itertools.product(*zip(p.min(0), p.max(0))))))
    return np.asarray(result, dtype=np.float32)


REWARD_NAMES = ['base_progress', 'trailing_foot_progress', 'velocity', 'upright',
                'height', 'clearance', 'lateral', 'rotation', 'action_rate',
                'effort', 'slip', 'collision', 'fall', 'timeout', 'success', 'time', 'waypoint']


def crossed_full_feet(lower_bounds, base_pos, far):
    return (lower_bounds[:, :, 0].amin(1) > far + .005) & (base_pos[:, 0] > far + .03)


class VerifiedCrossingEnv(CrossingEnvNoArm):
    def __init__(self, n_envs=256, seed=0, height=.08, center=.14, thickness=.08,
                 friction=.85, body_height=.4, max_steps=400, camera=False,
                 randomize=True, waypoints=False, settle_reset_prob=0., action_filter=.5,
                 lift_curriculum=False, goal_obs_scale=1., ik_prior=False, com_guidance=False,
                 lead_left=False, settle_action_gain=1., autoregressive_rho=0., synergy_actions=False,
                 render_env_idx=None, motor_realism=False, guided_reference=False,
                 residual_scale=1., firmware_force=False,obstacle_spec=None,obstacle_asset_dir=None,lateral_workspace=.24):
        if not .24<=lateral_workspace<=.8:raise ValueError('Invalid declared lateral workspace')
        self.lateral_workspace=float(lateral_workspace)
        self.firmware_force=firmware_force
        self.ready = False
        self.randomize = randomize
        self.waypoints = waypoints
        self.settle_reset_prob = settle_reset_prob
        self.action_filter = action_filter
        self.lift_curriculum = lift_curriculum
        self.goal_obs_scale = goal_obs_scale
        self.ik_prior = ik_prior
        self.com_guidance = com_guidance
        self.lead_left = lead_left
        self.settle_action_gain = settle_action_gain
        self.autoregressive_rho = autoregressive_rho
        self.synergy_actions = synergy_actions
        self.motor_realism = motor_realism
        self.guided_reference = guided_reference
        self.residual_scale = residual_scale
        if guided_reference and (not waypoints or not com_guidance or ik_prior or lift_curriculum):
            raise ValueError('Guided reference requires waypoints and COM guidance, without legacy IK/lift curriculum')
        if guided_reference and autoregressive_rho:
            raise ValueError('Guided reference currently uses a diagonal Gaussian residual policy')
        if (ik_prior or com_guidance) and not waypoints:
            raise ValueError('IK/COM guidance requires end-effector waypoint observations')
        super().__init__(n_envs=n_envs, seed=seed, height=height, center=center,
                         thickness=thickness, friction=friction, body_height=body_height,
                         max_steps=max_steps, camera=camera, goal_reset_prob=0.,
                         obstacle_spec=obstacle_spec,obstacle_asset_dir=obstacle_asset_dir,
                         render_env_idx=render_env_idx, control_substep_dt=.001 if firmware_force else .005)
        self.corners = torch.tensor(foot_corners(), device=self.device)
        # Link-local Z is NOT the sole normal in this CAD model. Determine
        # the sole-up direction from the level nominal foot frame instead.
        import pinocchio as pin
        import bruce_expert as bx
        model = bx._PIN['model']
        data = model.createData()
        pin.forwardKinematics(model, data, bx.row_to_pin(self.row))
        pin.updateFramePlacements(model, data)
        self.sole_normals = torch.tensor(np.array([
            data.oMf[model.getFrameId('ankle_pitch_link_'+s)].rotation.T @ np.array([0.,0.,1.])
            for s in ('r','l')]), device=self.device, dtype=torch.float32)
        self.episode_id = torch.arange(self.n, device=self.device, dtype=torch.int64)
        self.next_episode_id = self.n
        self.total_curriculum_success = 0
        self.strength = torch.ones((self.n, 1), device=self.device)
        self.friction_ratio = torch.ones(self.n, device=self.device)
        self.episode_collision = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.reset_pending = torch.zeros_like(self.episode_collision)
        self.phase = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        self.lift_goal_z = torch.full((self.n,), .025 + self.height + .035, device=self.device)
        self.prior_q = self.nominal.expand(self.n, -1).clone()
        self.previous_raw_action = torch.zeros((self.n, NJ), device=self.device)
        self.phase_elapsed = torch.zeros(self.n, device=self.device)
        self.action_matrix = torch.diag(self.scales).clone()
        if self.synergy_actions:
            # Invertible leg action basis: flexion, forward swing, and foot
            # pitch. Flexion/forward exploration preserve ankle pitch sum,
            # unlike independently shaking three pitch joints.
            self.action_matrix.zero_()
            for o in (0, 5):
                self.action_matrix[o, o] = .15
                self.action_matrix[o+2, o+2] = .35
                self.action_matrix[o+1, o+1] = .35
                self.action_matrix[o+3, o+1] = -.70
                self.action_matrix[o+4, o+1] = .35
                self.action_matrix[o+1, o+3] = .30
                self.action_matrix[o+4, o+3] = -.30
                self.action_matrix[o+1, o+4] = .10
                self.action_matrix[o+4, o+4] = .10
        if self.com_guidance:
            import genesis as gs
            self.com_ref = gs.link_ref_frame.link_COM
            self.link_masses = self.robot.get_links_mass()
            if self.link_masses.ndim == 1:
                self.link_masses = self.link_masses[None]
            self.mass_weights = self.link_masses / self.link_masses.sum(-1, keepdim=True)
            com = (self.robot.get_links_pos(ref=self.com_ref) * self.mass_weights[:, :, None]).sum(1)
            self.nominal_com_offset = (com - self.state[0]).mean(0)
        self.ready = True
        self.reset(torch.arange(self.n, device=self.device), first=True)
        self.observe()
        self.obs_dim = self.obs.shape[1]
        if self.motor_realism:
            from koala_actuator import KoalaActuator
            self.actuators = KoalaActuator(self.n, self.device, self.state[4].clone(), self.lower, self.upper)
            self.actuators.reset(torch.arange(self.n,device=self.device), self.state[4], self.randomize)
            # Output-shaft reflected inertia transformed through the leg linkage.
            diagonal = .00182*self.actuators.jb.square().sum(0)
            self.robot.set_dofs_armature(diagonal.cpu().numpy(), dofs_idx_local=self.joint_ids)
        if self.guided_reference:
            from guided_crossing_reference import GuidedCrossingReference
            self.reference_plan = GuidedCrossingReference(self)
            self.observe()
            self.obs_dim = self.obs.shape[1]
        if self.ik_prior:
            from crossing_ik_prior import solve_joint_reference
            saved = self.lift_goal_z.clone()
            tables, errors = [], []
            for phase in range(7):
                refs, errs = [], []
                for lift in (.045, .065, .085, .105, .125, .025 + self.height + .035):
                    self.lift_goal_z.fill_(lift)
                    feet, base = self.goals(torch.full_like(self.phase, phase))
                    reference, error = solve_joint_reference(self.row, feet[0].cpu().numpy(),
                        base[0].cpu().numpy(), self.lower.cpu().numpy(), self.upper.cpu().numpy())
                    refs.append(reference)
                    errs.append(error)
                tables.append(refs)
                errors.append(errs)
            self.lift_goal_z.copy_(saved)
            self.reference_table = torch.tensor(np.asarray(tables), device=self.device)
            self.reference_ik_errors = errors
            self.observe()

    def reset(self, ids, first=False):
        if not self.ready:
            return super().reset(ids)
        if not len(ids):
            return
        q = self.initial.expand(len(ids), -1).clone()
        if self.randomize:
            q[:, 7:] += .005 * torch.randn((len(ids), NJ), device=self.device)
            q[:, 0] += .008 * (2 * torch.rand(len(ids), device=self.device) - 1)
            yaw = .015 * (2 * torch.rand(len(ids), device=self.device) - 1)
            q[:, 3] = torch.cos(yaw / 2)
            q[:, 6] = torch.sin(yaw / 2)
            self.strength[ids] = .95 + .1 * torch.rand((len(ids), 1), device=self.device)
            # Per-link contact friction multiplier; nominal pair friction is Genesis dependent.
            self.friction_ratio[ids] = .85 + .3 * torch.rand(len(ids), device=self.device)
            self.robot.set_friction_ratio(self.friction_ratio[ids, None].expand(-1, self.robot.n_links), envs_idx=ids)
        else:
            self.strength[ids]=1.
            self.friction_ratio[ids]=1.
            self.robot.set_friction_ratio(self.friction_ratio[ids,None].expand(-1,self.robot.n_links),envs_idx=ids)
        near_goal = torch.rand(len(ids), device=self.device) < self.settle_reset_prob
        q[:, 0] += near_goal * (self.center + self.thickness / 2 + .055 - float(self.row[0]))
        self.full_start[ids] = ~near_goal
        self.robot.set_qpos(q, envs_idx=ids, zero_velocity=True)
        # A randomized knee angle must not spawn a sole inside the floor.
        feet = self.robot.get_links_pos(links_idx_local=self.foot_ids, envs_idx=ids)
        fq = self.robot.get_links_quat(links_idx_local=self.foot_ids, envs_idx=ids)
        corners = rotate(fq[:, :, None].expand(-1, -1, 8, -1),
                         self.corners[None].expand(len(ids), -1, -1, -1)) + feet[:, :, None]
        q[:, 2] -= corners[:, :, :, 2].amin((1, 2)) - .0005
        self.robot.set_qpos(q, envs_idx=ids, zero_velocity=True)
        if not first:
            self.episode_id[ids] = torch.arange(self.next_episode_id,
                                               self.next_episode_id + len(ids), device=self.device)
            self.next_episode_id += len(ids)
        self.action[ids] = 0
        self.elapsed[ids] = 0
        self.hold[ids] = 0
        self.hit[ids] = False
        self.ep_reward[ids] = 0
        self.episode_collision[ids] = False
        self.reset_pending[ids] = False
        self.phase[ids] = 0
        self.phase[ids[near_goal]] = 6
        self.lift_goal_z[ids] = .045 if self.lift_curriculum else .025 + self.height + .035
        self.prior_q[ids] = self.nominal
        self.previous_raw_action[ids] = 0
        self.phase_elapsed[ids] = 0
        if hasattr(self, 'actuators'):
            self.actuators.reset(ids, self.robot.get_dofs_position()[:, 6:][ids], self.randomize)

    def goals(self, phase=None):
        """End-effector waypoints are rewards/observations, never pose writes.

        Lift right; move it over; place it; lift left; move it over; place it;
        settle. PPO must discover joint torques and balance to reach each one.
        """
        phase = self.phase if phase is None else phase
        if hasattr(self, 'reference_plan'):
            _, feet, base = self.reference_plan.sample(phase, self.phase_elapsed)
            return feet, base
        far = self.center + self.thickness / 2
        landing_r, landing_l = far + .07, far + .09
        z = .025 + self.height + .035
        feet = torch.tensor([[[0., -.0759, z], [0., .0759, .025]],
                             [[landing_r, -.0759, z], [0., .0759, .025]],
                             [[landing_r, -.0759, .025], [0., .0759, .025]],
                             [[landing_r, -.0759, .025], [0., .0759, z]],
                             [[landing_r, -.0759, .025], [landing_l, .0759, z]],
                             [[landing_r, -.0759, .025], [landing_l, .0759, .025]],
                             [[landing_r, -.0759, .025], [landing_l, .0759, .025]]],
                            device=self.device)
        base = torch.tensor([[float(self.row[0]), .045, .40], [.07, .04, .40],
                             [.10, 0., .40], [.17, -.04, .38], [.22, -.03, .38],
                             [.235, 0., .40], [.235, 0., .40]], device=self.device)
        if self.com_guidance:
            base[[0, 1], 1] = .09
            base[[3, 4], 1] = -.09
        feet = feet[phase].clone()
        base = base[phase].clone()
        if self.lead_left:
            feet = feet.flip(1)
            feet[:, :, 1] *= -1
            base[:, 1] *= -1
        if self.lift_curriculum:
            lifting = (phase == 0) | (phase == 3)
            active = self.active_foot(phase)
            ids = lifting.nonzero().flatten()
            feet[ids, active[ids], 2] = self.lift_goal_z[ids]
        return feet, base

    def active_foot(self, phase=None):
        phase = self.phase if phase is None else phase
        active = (phase >= 3).long()
        return 1 - active if self.lead_left else active

    def observe(self):
        obs = super().observe()
        if self.ready and self.waypoints:
            feet, base = self.goals()
            self.obs = torch.cat((obs, self.goal_obs_scale * (feet - self.state[6]).flatten(1),
                                  self.goal_obs_scale * (base - self.state[0]),
                                  torch.nn.functional.one_hot(self.phase, 7).float()), -1)
            if self.com_guidance:
                coms = self.robot.get_links_pos(ref=self.com_ref)
                velocities = self.robot.get_links_vel(ref=self.com_ref)
                self.com_pos = (coms * self.mass_weights[:, :, None]).sum(1)
                self.com_vel = (velocities * self.mass_weights[:, :, None]).sum(1)
                self.com_target = base + self.nominal_com_offset
                self.com_target[:, 1] = torch.where((self.phase == 0) | (self.phase == 1), .0759,
                    torch.where((self.phase == 3) | (self.phase == 4), -.0759, 0.))
                if self.lead_left:
                    self.com_target[:, 1] *= -1
                if hasattr(self, 'reference_plan'):
                    self.com_target = self.reference_plan.sample_com(self.phase,self.phase_elapsed)
                self.obs = torch.cat((self.obs, 5 * (self.com_target - self.com_pos),
                                      .5 * self.com_vel), -1)
        if self.ready and self.autoregressive_rho > 0:
            self.obs = torch.cat((self.obs, self.previous_raw_action), -1)
        if self.ready and self.guided_reference:
            duration = self.reference_plan.duration[self.phase] if hasattr(self, 'reference_plan') else torch.ones_like(self.phase_elapsed)
            progress = (self.phase_elapsed/duration).clamp(0,1)[:,None]
            self.obs = torch.cat((self.obs, progress), -1)
        return self.obs

    def geometry(self):
        foot = self.state[6]
        quat = self.robot.get_links_quat(links_idx_local=self.foot_ids)
        corners = rotate(quat[:, :, None, :].expand(-1, -1, 8, -1),
                         self.corners[None].expand(self.n, -1, -1, -1)) + foot[:, :, None]
        return corners.amin(2), corners.amax(2), quat

    def snapshot(self):
        lo, hi, fq = self.geometry()
        result = dict(qpos=self.robot.get_qpos().clone(),
                    qvel=self.robot.get_dofs_velocity().clone(),
                    feet=torch.cat((self.state[6], fq), -1).clone(),
                    foot_bounds=torch.stack((lo, hi), 2),
                    foot_force=self.robot.get_links_net_contact_force()[:, self.foot_ids].clone(),
                    contact=self.state[8].clone(), episode_id=self.episode_id.clone(),
                    full_start=self.full_start.clone(),
                    lift_goal_z=self.lift_goal_z.clone(),
                    previous_raw_action=self.previous_raw_action.clone(),
                    episode_step=self.elapsed.clone(), strength=self.strength.clone(),
                    friction_ratio=self.friction_ratio.clone())
        if self.com_guidance:
            result.update(com_pos=self.com_pos.clone(), com_vel=self.com_vel.clone(), com_target=self.com_target.clone())
        if self.guided_reference:
            result['phase_elapsed'] = self.phase_elapsed.clone()
        return result

    def support_status(self):
        """Measured gate conditions; projected AABB is a diagnostic approximation."""
        lo, hi, quat = self.geometry()
        ids = torch.arange(self.n, device=self.device)
        support = 1-self.active_foot()
        margin = torch.minimum(self.com_pos[:,:2]-lo[ids,support,:2],
                               hi[ids,support,:2]-self.com_pos[:,:2]).amin(-1)
        normals = rotate(quat, self.sole_normals[None].expand(self.n,-1,-1))
        up = normals[ids,support,2]
        force = self.robot.get_links_net_contact_force()[:,self.foot_ids,2][ids,support]
        weight = self.link_masses.sum(-1)*9.81
        checks = torch.stack((margin > .002, self.com_vel[:,:2].norm(dim=-1)<.12,
                              self.state[8][ids,support], up>.98, force>.7*weight), -1)
        return dict(support_checks=checks, support_ready=checks.all(-1),
                    support_margin_m=margin, support_sole_up=up,
                    support_load_fraction=force/weight)

    @torch.no_grad()
    def step(self, action):
        if self.reset_pending.any():
            raise RuntimeError('Capture terminal state then call reset_done() before step')
        old_pos = self.state[0].clone()
        old_min = self.state[6][:, :, 0].amin(1).clone()
        if self.waypoints:
            old_phase = self.phase.clone()
            waypoint_feet, waypoint_base = self.goals()
            old_foot_error = (self.state[6] - waypoint_feet).norm(dim=-1).sum(-1)
            old_base_error = (self.state[0] - waypoint_base).norm(dim=-1)
            if self.com_guidance:
                old_com_target = self.com_target.clone()
                old_com_error = (self.com_pos - old_com_target).norm(dim=-1)
        previous = self.action.clone()
        gain = torch.where(self.phase == 6, self.settle_action_gain, 1.)[:, None]
        self.action = (1 - self.action_filter) * self.action + self.action_filter * gain * action.clamp(-2., 2.)
        if self.guided_reference:
            self.prior_q, _, _ = self.reference_plan.sample(self.phase, self.phase_elapsed)
            target = self.prior_q + self.residual_scale*(self.action @ self.action_matrix.T)
        elif self.ik_prior:
            level = ((self.lift_goal_z - .045) / .02).round().long().clamp(0, 5)
            reference = self.reference_table[self.phase, level]
            self.prior_q = .85 * self.prior_q + .15 * reference
            target = self.prior_q + self.action @ self.action_matrix.T
        else:
            target = self.nominal + self.action @ self.action_matrix.T
        target = target.clamp(self.lower + .01, self.upper - .01)
        torque_control = getattr(self, 'external_torque_controller', None)
        if self.motor_realism and torque_control is None:
            target = self.actuators.govern_reference(target, self.dt)
        sub_motor_speed, sub_motor_torque, sub_motor_envelope = [], [], []
        sub_torque_request = [];drive_commands=[]
        contacts = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        collision_link_count=torch.zeros((self.n,self.robot.n_links),device=self.device,dtype=torch.int32)
        effort = torch.zeros(self.n, device=self.device)
        peak_tau = torch.zeros((self.n, NJ), device=self.device)
        peak_current = torch.zeros_like(peak_tau)
        command_groups=getattr(self,'force_command_groups',4)
        if command_groups not in (4,10) or (command_groups!=4 and not self.firmware_force):
            raise ValueError('Require default200Hz or native500Hz force commands')
        for _ in range(command_groups):
            q = self.robot.get_dofs_position()[:, 6:]
            dq = self.robot.get_dofs_velocity()[:, 6:]
            raw = self.strength * (self.ff + self.kp * (target - q) - self.kd * dq)
            if torque_control is not None:
                raw = torque_control()
            elif self.guided_reference:
                # Lightweight measured-state balance feedback, applied through
                # leg motors and the same actuator envelope as the policy.
                quat=self.robot.get_qpos()[:,3:7]
                roll=torch.atan2(2*(quat[:,0]*quat[:,1]+quat[:,2]*quat[:,3]),
                                 1-2*(quat[:,1].square()+quat[:,2].square()))
                correction=(12*(self.com_pos[:,1]-self.com_target[:,1])+
                            2*self.com_vel[:,1]+4*roll+
                            .5*self.robot.get_links_ang(links_idx_local=[0])[:,0,0]).clamp(-2,2)
                raw[:,2]+=correction
                raw[:,7]+=correction
            sub_torque_request.append(raw.clone())
            if self.firmware_force:drive_commands.append(self.force_command.clone())
            for local_tick in range(20//command_groups if self.firmware_force else 1):
                local_request=raw
                if self.firmware_force:
                    q=self.robot.get_dofs_position()[:,6:]
                    dq=self.robot.get_dofs_velocity()[:,6:]
                    motor_q,velocity_map,_=self.actuators.native_maps(q)
                    motor_q=motor_q.clone();motor_q[:,[0,5]]+=np.pi/2
                    motor_v=(velocity_map@dq[...,None]).squeeze(-1)
                    reference=self.force_command
                    motor_request=reference[:,:10]+.35*(10*(reference[:,10:20]-motor_q)+(reference[:,20:30]-motor_v))
                    local_request=(velocity_map.transpose(-1,-2)@motor_request[...,None]).squeeze(-1)
                tau = local_request.clamp(-10.5, 10.5)
                if not (self.motor_realism and self.actuators.native_frames):
                    motors = torch.cat((tau[:, :5] @ self.motor_r, tau[:, 5:] @ self.motor_l), -1)
                    scale = (10.46 / motors.abs().amax(-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.)
                    tau *= scale
                if self.motor_realism:
                    tau, motor_speed, motor_torque, envelope = self.actuators.apply(tau, dq, .001 if self.firmware_force else .005, q)
                    sub_motor_speed.append(motor_speed.clone())
                    sub_motor_torque.append(motor_torque.clone())
                    sub_motor_envelope.append(envelope.clone())
                self.robot.control_dofs_force(tau, dofs_idx_local=self.joint_ids)
                self.scene.step()
                for obstacle in self.obstacle_entities:
                    pairs=self.robot.get_contacts(with_entity=obstacle,is_padded=True)
                    valid=pairs['valid_mask'];contacts |= valid.any(1)
                    for key in ('link_a','link_b'):
                        local=pairs[key]-self.robot.links[0].idx
                        mask=valid & (local>=0) & (local<self.robot.n_links)
                        collision_link_count.scatter_add_(1,local.long().clamp(0,self.robot.n_links-1),mask.to(torch.int32))
                effort += tau.square().sum(-1) / (20 if self.firmware_force else 4)
                peak_tau = torch.maximum(peak_tau, tau.abs())
                actual_motor = motor_torque if self.motor_realism else torch.cat((tau[:,:5]@self.motor_r, tau[:,5:]@self.motor_l),-1)
                peak_current = torch.maximum(peak_current, actual_motor.abs() / .35)
        self.hit |= contacts
        self.elapsed += 1
        self.phase_elapsed += self.dt
        self.previous_raw_action = action.clamp(-2., 2.).clone()
        self.observe()
        if self.guided_reference:
            # Lift only after measured COM and support contact agree with the
            # planned support foot. The reference clock waits on real physics.
            gate = self.reference_plan.transfer_fraction*self.reference_plan.duration[self.phase]
            support_diagnostics = self.support_status()
            support_ready = support_diagnostics['support_ready']
            lifting = (self.phase==0)|(self.phase==3)
            waiting = lifting & (self.phase_elapsed-self.dt <= gate) & (~support_ready)
            self.phase_elapsed = torch.where(waiting, torch.minimum(self.phase_elapsed,gate),self.phase_elapsed)
            self.observe()
        pos, quat, vel, ang, q, dq, foot, fv, contact = self.state
        lo, hi, _ = self.geometry()
        up = 1 - 2 * (quat[:, 1].square() + quat[:, 2].square())
        finite = torch.isfinite(self.obs).all(-1) & torch.isfinite(self.robot.get_qpos()).all(-1)
        # The entire robot must cross the 50 cm bar, not go around its ends.
        bypass = (lo[:, :, 1].amin(1) < -self.lateral_workspace-.005) | (hi[:, :, 1].amax(1) > self.lateral_workspace+.005)
        fell = (pos[:, 2] < .23) | (up < .70) | (pos[:, 1].abs() > self.lateral_workspace) | bypass | (~finite)
        actuator_fault = self.actuators.guard(q,dq) if self.motor_realism else torch.zeros_like(fell)
        if self.motor_realism:
            actuator_fault |= torch.stack(sub_motor_speed,1).abs().amax((1,2)) > 10
        fell |= actuator_fault
        far = self.center + self.thickness / 2
        goal = far + .09
        fell |= (pos[:, 0] < -.28) | (pos[:, 0] > goal + .30)
        goal_reached = crossed_full_feet(lo, pos, far)
        stable = goal_reached & (up > .98) & (vel.norm(dim=-1) < .10) & \
                 (ang.norm(dim=-1) < .35) & contact.all(-1) & (~self.hit) & (~fell)
        self.hold = torch.where(stable, self.hold + 1, torch.zeros_like(self.hold))
        success = self.hold >= getattr(self,'required_hold_steps',50)
        timeout = (self.elapsed >= self.max_steps) & (~success) & (~fell)
        target_vx = ((goal - pos[:, 0]) * 1.5).clamp(0., .18)
        r = torch.zeros((self.n, len(REWARD_NAMES)), device=self.device)
        r[:, 0] = 40 * (pos[:, 0].clamp(max=goal) - old_pos[:, 0].clamp(max=goal)).clamp(-.04, .04)
        r[:, 1] = 35 * (foot[:, :, 0].amin(1).clamp(max=goal) - old_min.clamp(max=goal)).clamp(-.04, .04)
        # A fall must never be a cheap way to escape a negative-return episode.
        # Standing earns much less than velocity tracking, but remaining upright
        # has positive value while the agent discovers stepping.
        r[:, 2] = 1.0 * torch.exp(-((vel[:, 0] - target_vx) / .12).square())
        r[:, 3] = .20 * up - .4 * (1 - up)
        r[:, 4] = .20 * torch.exp(-((pos[:, 2] - float(self.row[2])) / .08).square())
        # Penalize insufficient sole height only while a foot overlaps the box in x.
        overlap = (hi[:, :, 0] > self.center - self.thickness / 2) & (lo[:, :, 0] < far)
        r[:, 5] = -.3 * ((self.height + .012 - lo[:, :, 2]).clamp(min=0) / .1 * overlap).sum(-1)
        r[:, 6] = -.5 * vel[:, 1].square() - .15 * (pos[:, 1] / .15).square()
        r[:, 7] = -.01 * ang.square().sum(-1) - .1 * quat[:, 3].square()
        r[:, 8] = -.008 * (self.action - previous).square().sum(-1)
        r[:, 9] = -.0001 * effort
        r[:, 10] = -.03 * (fv[:, :, :2].square().sum(-1) * contact).sum(-1)
        r[:, 11] = -5 * (contacts & ~self.episode_collision).float() - .03 * contacts.float()
        r[:, 12] = -50 * fell.float()
        r[:, 13] = -5 * timeout.float()
        r[:, 14] = 150 * success.float() + .15 * stable.float()
        r[:, 15] = -.025
        if self.waypoints:
            active = self.active_foot(old_phase)
            err = (foot - waypoint_feet).norm(dim=-1)
            active_error = err.gather(1, active[:, None])[:, 0]
            active_contact = contact.gather(1, active[:, None])[:, 0]
            other_contact = contact.gather(1, (1 - active)[:, None])[:, 0]
            land_phase = (old_phase == 2) | (old_phase == 5)
            reached = (active_error < .025) & other_contact & \
                      torch.where(land_phase, active_contact, ~active_contact) & (old_phase < 6) & (~fell)
            if self.guided_reference:
                ready_time = self.phase_elapsed >= self.reference_plan.duration[old_phase]
                support_error = (self.com_pos-old_com_target)[:,:2].norm(dim=-1)
                reached &= ready_time & (active_error < .015) & (support_error < .035) & (~self.hit)
            lift_milestone = torch.zeros_like(reached)
            if self.lift_curriculum:
                lifting = (old_phase == 0) | (old_phase == 3)
                lift_milestone = reached & lifting & (self.lift_goal_z < .025 + self.height + .035 - .001)
                self.lift_goal_z = torch.where(lift_milestone,
                    (self.lift_goal_z + .02).clamp(max=.025 + self.height + .035), self.lift_goal_z)
                reached &= ~lift_milestone
            self.phase = torch.where(reached, self.phase + 1, self.phase)
            self.phase_elapsed = torch.where(reached, torch.zeros_like(self.phase_elapsed), self.phase_elapsed)
            if self.lift_curriculum:
                self.lift_goal_z[reached & (old_phase == 2)] = .045
            r[:, 0] = 30 * (old_base_error - (pos - waypoint_base).norm(dim=-1)).clamp(-.03, .03)
            r[:, 1] = 40 * (old_foot_error - err.sum(-1)).clamp(-.04, .04)
            desired_stage_vx = torch.where((old_phase == 1) | (old_phase == 4), .12, 0.)
            r[:, 2] = .4 * torch.exp(-((vel[:, 0] - desired_stage_vx) / .12).square())
            r[:, 16] = 12 * reached.float() + 3 * lift_milestone.float()
            r[:, 13] = -50 * timeout.float()
            r[:, 14] = 500 * success.float() + .15 * stable.float()
            if self.com_guidance:
                com_error = self.com_pos - old_com_target
                r[:, 0] = 30 * (old_com_error - com_error.norm(dim=-1)).clamp(-.03, .03)
                widths = torch.tensor([.06, .035, .07], device=self.device)
                r[:, 0] += .6 * torch.exp(-(com_error / widths).square().sum(-1))
                foot_widths = torch.tensor([.05, .03, .015], device=self.device)
                r[:, 1] += .6 * torch.exp(-((foot - waypoint_feet) / foot_widths).square().sum(-1)).mean(-1)
                r[:, 2] *= .5
                r[:, 13] = -150 * timeout.float()
                r[:, 14] = 750 * success.float() + .15 * stable.float()
            # Recompute only observations after the discrete phase change.
            self.observe()
        r = torch.nan_to_num(r, nan=-20., posinf=0., neginf=-20.)
        reward = r.sum(-1)
        self.ep_reward += reward
        self.episode_collision |= contacts
        self.reset_pending = fell | timeout | success
        # 0 ongoing, 1 strict screen success, 2 fall/out-of-corridor, 3 collision timeout, 4 timeout.
        outcome = torch.zeros(self.n, dtype=torch.int8, device=self.device)
        outcome = torch.where(timeout, torch.where(self.hit, 3, 4), outcome).to(torch.int8)
        outcome[fell] = 2
        outcome[success & self.full_start] = 1
        outcome[success & ~self.full_start] = 5
        self.last = dict(reward_components=r, target=target, torque=tau.clone(),
                         obstacle_contact_links=collision_link_count>0,
                         joint_torque_request_substeps=torch.stack(sub_torque_request,1),
                         torque_peak=peak_tau, motor_current_peak=peak_current,
                         obstacle_contact=contacts, terminated=fell | success,
                         truncated=timeout, success=success & self.full_start, outcome=outcome, hold=self.hold.clone(),
                         waypoint_phase=self.phase.clone(),
                         root_control_force=self.robot.get_dofs_control_force()[:, :6].clone())
        if self.firmware_force:self.last["drive_command_substeps"]=torch.stack(drive_commands,1)
        if self.guided_reference:
            self.last.update(**support_diagnostics, support_gate_waiting=waiting)
        if self.motor_realism:
            self.last.update(motor_velocity_substeps=torch.stack(sub_motor_speed,1),
                             motor_torque_substeps=torch.stack(sub_motor_torque,1),
                             motor_envelope_substeps=torch.stack(sub_motor_envelope,1),
                             motor_dose_proxy=self.actuators.dose.clone(),
                             battery_voltage_assumed=self.actuators.voltage.clone(),
                             actuator_operating_guard_fault=actuator_fault)
            if torque_control is None:
                self.last.update(motor_command_position=self.actuators.reference_motor.clone(),
                                 motor_command_velocity=self.actuators.reference_velocity.clone())
        ids = self.reset_pending.nonzero().flatten()
        info = dict(episodes=len(ids), successes=int((success & self.full_start).sum()),
                    curriculum_successes=int((success & ~self.full_start).sum()), falls=int(fell.sum()),
                    timeouts=int(timeout.sum()), collisions=int((self.hit[ids]).sum()),
                    episode_return=float(self.ep_reward[ids].sum()),
                    max_x=float(pos[:, 0].max()), mean_x=float(pos[:, 0].mean()),
                    max_current=float(peak_current.max()))
        self.total_episodes += len(ids)
        self.total_screen_success += info['successes']
        self.total_curriculum_success += info['curriculum_successes']
        return self.obs, reward, self.reset_pending.clone(), info

    def reset_done(self):
        self.reset(self.reset_pending.nonzero().flatten())
        return self.observe()
