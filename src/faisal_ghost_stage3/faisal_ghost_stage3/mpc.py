"""Bounded sampling nonlinear MPC using current LiDAR and optional learned data.

No solver install, file cache, or track assets. Exploration can use a
cache-free Numba rollout compiled before motion. A fixed random seed
samples control perturbations only; it contains no geometric information.
"""
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from .core import LocalPlanner, MAX_STEER, WHEELBASE


class ShootingMPC:
    def __init__(self, horizon=1.0, samples=32):
        if not np.isfinite(horizon):
            raise ValueError('MPC horizon must be finite')
        horizon=float(np.clip(horizon,.5,1.5))
        self.steps = int(np.clip(round(horizon/.05), 10, 30))
        self.dt = float(horizon)/self.steps
        self.samples = int(np.clip(samples,16,64))
        self.rng = np.random.default_rng(19)
        self.warm = None
        self.lateral_budget=3.5;self.acceleration_budget=3.;self.braking_budget=4.
        self.compiled_rollout=False

    def solve(self, speed, steering, reference, tree, speed_cap):
        """Optimize four steering/speed blocks; execute only the first input."""
        steps, dt, count = self.steps, self.dt, self.samples
        tangents = np.diff(np.vstack([[0.,0.],reference]),axis=0)
        headings = np.arctan2(tangents[:,1],tangents[:,0])
        reference_tree=cKDTree(np.vstack([[0.,0.],reference]))
        feed = np.clip(np.arctan(WHEELBASE*np.gradient(np.unwrap(headings))/np.maximum(np.linalg.norm(tangents,axis=1),.1)),-MAX_STEER,MAX_STEER)
        blocks = np.minimum(np.arange(steps)*4//steps,3)
        nominal = np.column_stack([[np.median(feed[blocks==i]) for i in range(4)],np.full(4,speed_cap)])
        mean = nominal.copy() if self.warm is None else .4*self.warm+.6*nominal
        sigma = np.tile([.07,max(.5,.18*speed_cap)],(4,1))
        best_cost, best = float('inf'), nominal
        min_margin = -float('inf')
        for _ in range(2):
            controls = mean[None,:,:]+self.rng.standard_normal((count,4,2))*sigma[None,:,:]
            controls[0],controls[1] = nominal,mean
            controls[:,:,0] = np.clip(controls[:,:,0],-MAX_STEER,MAX_STEER)
            controls[:,:,1] = np.clip(controls[:,:,1],0,speed_cap)
            if self.compiled_rollout:
                from .exploration_rollout import rollout as particle_rollout
                rollout,cost=particle_rollout(controls,blocks,float(speed),float(steering),steps,dt,speed_cap,
                    self.lateral_budget,self.acceleration_budget,self.braking_budget)
            else:
                x,y,yaw = np.zeros((3,count))
                v,delta = np.full(count,max(0.,speed)),np.full(count,steering)
                command_delta = np.full(count,steering)
                cost = np.zeros(count)
                rollout = np.zeros((count,steps,3))
                for j in range(steps):
                    u = controls[:,blocks[j],:]
                    previous = command_delta.copy()
                    command_delta += np.clip(u[:,0]-command_delta,-1.5*dt,1.5*dt)
                    delta += np.clip(8*(command_delta-delta),-3.,3.)*dt
                    v += np.clip(7*(u[:,1]-v),-self.braking_budget,self.acceleration_budget)*dt
                    omega = v*np.tan(delta)/WHEELBASE
                    x += v*np.cos(yaw+.5*omega*dt)*dt
                    y += v*np.sin(yaw+.5*omega*dt)*dt
                    yaw += omega*dt
                    rollout[:,j,:] = np.column_stack([x,y,yaw])
                    cost += .8*(v-speed_cap)**2
                    cost += 12*(command_delta-previous)**2+10*np.maximum(np.abs(v*omega)-self.lateral_budget,0.)**2
            # Check both body circles at every rollout sample.
            centers = np.stack([np.stack([rollout[:,:,0]+o*np.cos(rollout[:,:,2]),rollout[:,:,1]+o*np.sin(rollout[:,:,2])],axis=-1) for o in (.02,.26)],axis=-2)
            distances,_ = tree.query(centers.reshape(-1,2))
            margins = distances.reshape(count,steps,2).min(axis=-1)-.24
            cost += np.sum(2500*np.maximum(.12-margins,0)**2,axis=1)
            cost += 1e6*np.any(margins < .035,axis=1)
            path_error,nearest=reference_tree.query(rollout[:,:,:2].reshape(-1,2))
            nearest=np.clip(nearest.reshape(count,steps)-1,0,steps-1)
            heading_error=(rollout[:,:,2]-headings[nearest]+np.pi)%(2*np.pi)-np.pi
            cost += 12*np.sum(path_error.reshape(count,steps)**2,axis=1)+.6*np.sum(heading_error**2,axis=1)
            cost += .3*np.sum((rollout[:,-1,:2]-reference[-1])**2,axis=1)
            order = np.argsort(cost)
            winner = int(order[0])
            if cost[winner] < best_cost:
                best_cost,best = float(cost[winner]),controls[winner].copy()
                min_margin = float(margins[winner].min())
            elite = controls[order[:6]]
            mean = elite.mean(axis=0)
            sigma = np.maximum(elite.std(axis=0), [.008,.12])
        self.warm = best.copy()
        return float(best[0,0]),float(best[0,1]),min_margin,best_cost


class PredictivePlanner:
    """MPC with an independent LiDAR arc guard and recoverable route fallback."""
    def __init__(self,max_speed=6.,horizon=1.0,use_mpc=True):
        self.local = LocalPlanner(max_speed)
        self.safe_lateral=2.6;self.safe_braking=2.5;self.safe_acceleration=2.5
        self.mpc = ShootingMPC(horizon)
        self.use_mpc = bool(use_mpc)
        self.command_speed = 0.
        self.steering = 0.
        self.cooldown = 0.
        self.reference = None
        self.optimized_reference=False
        self.trajectory_tracking='mpc'
        self.debug = {}
        self.compute_ms = 0.

    def step(self,ranges,angle_min,angle_increment,range_max,speed,dt=.04,preferred=None,speed_cap=None):
        started = time.perf_counter()
        external_speed_cap=speed_cap if preferred is None else None
        self.cooldown = max(0.,self.cooldown-dt)
        if self.cooldown > 0:
            preferred,speed_cap = None,None
        old_steering,old_speed = self.steering,self.command_speed
        self.local.steering,self.local.command_speed = old_steering,old_speed
        # A recorded practice path is advisory. It must not bias the local guard
        # into a blocked arc or impose its exploratory lap's zigzag speed profile.
        steer,command,reason = self.local.step(ranges,angle_min,angle_increment,range_max,speed,dt,None,None)
        if reason=='invalid_scan':
            self.command_speed=0.
            return steer,0.,reason
        # Reject path guidance before it forces a stop, rather than waiting 30 s.
        if preferred is not None and not self.optimized_reference and (abs(preferred-steer)>.10 or self.local.debug['free']<max(1.5,.35*speed+.1*speed*speed)):
            self.cooldown = 2.
            reason = 'reactive_route_fallback'
        context = self.local.context
        if self.optimized_reference and self.reference is not None and preferred is not None and self.trajectory_tracking=='pursuit':
            distances=np.arange(.1,15.01,.1)
            route=self.reference(distances)
            tangent=np.gradient(route,axis=0)
            tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
            centers=np.stack([route+o*tangent for o in (.02,.26)],axis=1)
            margins,_=context['tree'].query(centers.reshape(-1,2))
            blocked=margins.reshape(-1,2).min(axis=1)<.34
            free_route=float(distances[np.argmax(blocked)]-.1) if blocked.any() else 15.
            target_steer=float(np.clip(preferred,old_steering-1.5*dt,old_steering+1.5*dt))
            i=int(np.argmin(np.abs(context['candidates']-target_steer)))
            # The current steering must remain clear over the reaction interval;
            # subsequent braking preview follows the learned curved path.
            if context['free'][i]>max(1.,.25*speed+.4) and free_route>1.:
                cap=max(0.,-.625+math.sqrt(.625**2+5*max(0.,free_route-.55)))
                cap=min(cap,self.local.max_speed,speed_cap if speed_cap is not None else self.local.max_speed,
                        math.sqrt(2.6/max(abs(math.tan(target_steer)/WHEELBASE),.015)))
                command=min(cap,old_speed+self.safe_acceleration*max(.005,dt))
                if external_speed_cap is not None:command=min(command,external_speed_cap)
                self.steering,self.command_speed=target_steer,command
                self.debug.update(self.local.debug)
                self.debug['route_free']=free_route
                self.compute_ms=1000*(time.perf_counter()-started)
                return target_steer,command,'optimized_pursuit'
        if self.use_mpc and command > .2 and self.local.debug['free'] > 1.5:
            cap = context['target_speed']
            distance = np.arange(1,self.mpc.steps+1)*self.mpc.dt*max(.7,min(cap,max(speed,command)+.8))
            k = math.tan(steer)/WHEELBASE
            angle = k*distance
            reference = np.column_stack([distance*np.sinc(angle/np.pi),(1-np.cos(angle))/k if abs(k)>1e-8 else np.zeros_like(distance)])
            # Learned references are supplied only from event-generated practice data.
            if self.reference is not None and preferred is not None and not self.cooldown:
                learned_reference=self.reference(distance)
                # Blend only if both sensor and memory references agree locally.
                if self.optimized_reference:
                    tangents=np.diff(np.vstack([[0.,0.],learned_reference]),axis=0)
                    headings=np.arctan2(tangents[:,1],tangents[:,0])
                    centers=np.stack([learned_reference+o*np.column_stack([np.cos(headings),np.sin(headings)]) for o in (.02,.26)],axis=1)
                    clearance,_=context['tree'].query(centers.reshape(-1,2))
                    if clearance.min()>.34:
                        reference=learned_reference
                        cap=min(cap,speed_cap if speed_cap is not None else cap)
                        reason='optimized_route'
                    else:
                        self.cooldown=1.
                elif np.max(np.linalg.norm(learned_reference-reference,axis=1)) < .35:
                    reference=.7*reference+.3*learned_reference
                    if speed_cap is not None:
                        cap=min(cap,max(.95*cap,speed_cap))
                    reason='learned_blend'
                else:
                    self.cooldown=1.
            mpc_steer,mpc_speed,margin,cost = self.mpc.solve(speed,old_steering,reference,context['tree'],cap)
            candidate = float(np.clip(mpc_steer,old_steering-1.5*dt,old_steering+1.5*dt))
            idx = int(np.argmin(np.abs(context['candidates']-candidate)))
            free = float(context['free'][idx])
            # Model feasibility never overrides the independent scan braking guard.
            braking,reaction = self.safe_braking,.25
            safe_cap = max(0.,-braking*reaction+math.sqrt((braking*reaction)**2+2*braking*max(0.,free-.55)))
            if margin > .06 and free > 1.:
                steer = candidate
                curve_cap=math.sqrt(self.safe_lateral/max(abs(math.tan(candidate)/WHEELBASE),.015))
                command = min(mpc_speed,safe_cap,curve_cap,old_speed+self.safe_acceleration*max(.005,dt))
                reason = 'mpc_'+reason
                if self.mpc.compiled_rollout:
                    self.debug.update(executed_stop_cap=safe_cap,executed_curve_cap=curve_cap,executed_free=free)
            self.debug['mpc_margin']=margin
            self.debug['mpc_cost']=cost
        if external_speed_cap is not None:command=min(command,max(0.,external_speed_cap))
        self.steering,self.command_speed = steer,command
        self.debug.update(self.local.debug)
        self.compute_ms = 1000*(time.perf_counter()-started)
        return steer,command,reason
