"""Exploration-only, sensor-derived two-arc corner preview and reverse guard."""
import numpy as np
from scipy.spatial import cKDTree
from . import vehicle as veh

class CornerAssist:
    def __init__(self):
        self.side = 0
        self.until = 0.
        self.history = []
        self.last_record = -1e9
        self.last_reverse = 0.
        self.mode = 'NORMAL_EXPLORATION'
        self.escape_side = 0
        self.escape_since = None
        self.escape_until = 0.
        self.escape_cooldown = 0.

    def observe(self,t,pose,ranges,amin,inc,rmax):
        raw=np.asarray(ranges,dtype=float)
        if len(raw)<30 or not np.isfinite([amin,inc,rmax]).all() or inc<=0 or rmax<.5:
            return False
        a=amin+inc*np.arange(len(raw))
        valid=(np.isfinite(raw)&(raw>.03))|np.isposinf(raw)
        if np.mean(valid)<.8: return False
        rr=np.clip(np.where(valid,raw,.04),.04,rmax)
        self.scan=(np.asarray(pose),rr,amin,inc)
        hit=rr<rmax*.995
        p=np.column_stack((rr[hit]*np.cos(a[hit])+veh.LIDAR_X,rr[hit]*np.sin(a[hit])))
        self.tree=cKDTree(p if len(p) else [[1e4,1e4]])
        self.a=a; self.rr=rr
        if t-self.last_record>=.20:
            self.history.append(self.scan); self.history=self.history[-20:]; self.last_record=t
        return True

    def visible(self,points,pose,history):
        # A point is free only if an actual current/recent beam saw beyond it.
        x,y,h=pose; c,s=np.cos(h),np.sin(h)
        world=points@np.array([[c,s],[-s,c]])+np.array([x,y])
        seen=np.zeros(len(points),dtype=bool)
        for p,r,amin,inc in history:
            dx=world-p[:2]; c,s=np.cos(p[2]),np.sin(p[2])
            lx=c*dx[:,0]+s*dx[:,1]-veh.LIDAR_X; ly=-s*dx[:,0]+c*dx[:,1]
            ang=np.arctan2(ly,lx); dist=np.hypot(lx,ly)
            idx=np.rint((ang-amin)/inc).astype(int); good=(idx>=1)&(idx<len(r)-1)
            j=np.clip(idx,1,len(r)-2)
            seen |= good & (dist+.06<np.minimum(np.minimum(r[j-1],r[j]),r[j+1]))
        return seen

    @staticmethod
    def arc(steer,dist):
        k=np.tan(steer)/veh.WHEELBASE; h=k*dist
        return dist*np.sinc(h/np.pi), np.divide(1-np.cos(h),k,out=np.zeros_like(h),where=np.abs(k)>1e-8),h

    @staticmethod
    def centers(x,y,h):
        return np.stack([np.stack((x+o*np.cos(h),y+o*np.sin(h)),axis=-1) for o in (0.,.26)],axis=-2)

    def forward(self,t,pose,v,previous,dt):
        a,r=self.a,self.rr
        front=np.abs(a)<.20
        if not front.any(): return None
        ahead=float(np.percentile(r[front],30))
        # Broad side openings, including bearings beyond 90 degrees.
        sides=[]
        for sign in (1,-1):
            mask=(sign*a>.55)&(sign*a<2.25)
            sides.append(float(np.percentile(r[mask],85)) if mask.any() else 0.)
        trigger=ahead<max(2.0,.45*v+v*v/7.+.8) and max(sides)>max(1.3,1.35*ahead)
        if trigger and (not self.side or t>self.until):
            self.side=1 if sides[0]>=sides[1] else -1; self.until=t+1.1
        if not trigger and (t>self.until or (ahead>2.5 and max(sides)<1.35*ahead)): self.side=0
        if not self.side:
            self.mode='NORMAL_EXPLORATION'; return None
        self.mode='SHARP_CORNER'
        # Two independently steered segments; heading changes can exceed 90 deg.
        first=np.linspace(-veh.MAX_STEER,veh.MAX_STEER,17)
        second=np.linspace(-veh.MAX_STEER,veh.MAX_STEER,13)
        u,w,l=np.meshgrid(first,second,[.45,.85,1.25],indexing='ij'); u,w,l=u.ravel(),w.ravel(),l.ravel()
        f=np.linspace(.1,1.,10)[None,:]; x,y,h=self.arc(u[:,None],l[:,None]*f)
        xx,yy,hh=self.arc(w[:,None],np.linspace(.1,1.6,16)[None,:])
        c,s=np.cos(h[:,-1:]),np.sin(h[:,-1:]); xx,yy=x[:,-1:]+c*xx-s*yy,y[:,-1:]+s*xx+c*yy; hh=hh+h[:,-1:]
        X=np.concatenate((x,xx),axis=1); Y=np.concatenate((y,yy),axis=1); H=np.concatenate((h,hh),axis=1)
        centers=self.centers(X,Y,H); d=self.tree.query(centers.reshape(-1,2))[0].reshape(len(u),26,2).min(axis=2)
        safe=(d>.27).all(axis=1) & (np.abs(H).max(axis=1)<3.0)
        # The immediate segment must be observed, not merely lack wall hits.
        immediate=centers[:,:10:3].reshape(-1,2)
        safe &= self.visible(immediate,pose,self.history+[self.scan]).reshape(len(u),-1).all(axis=1)
        # Do not reward merely reaching the pointed wall: reward exit heading.
        score=1.5*self.side*H[:,-1]+.35*np.minimum(d[:,-1],2.)+.25*l-.2*np.abs(u-previous)
        score=np.where(safe,score,-np.inf)
        if not safe.any(): return None
        j=int(np.argmax(score)); steer=float(np.clip(u[j],previous-veh.MAX_STEER_RATE*dt,previous+veh.MAX_STEER_RATE*dt))
        # Check actual rate-limited steering over the immediate stopping arc.
        dist=np.arange(.05,1.51,.05); x,y,h=self.arc(steer,dist); d=self.tree.query(self.centers(x,y,h).reshape(-1,2))[0].reshape(-1,2).min(axis=1)
        bad=np.flatnonzero(d<.27); free=float(dist[bad[0]]-.05) if len(bad) else 1.5
        speed=min(1.4,max(0.,-0.7+np.sqrt(.49+5*max(0.,free-.18))))
        return steer,float(speed)

    def wall_escape(self,t,pose,v,previous,dt):
        # Compare swept rectangular body clearance, not a fixed inflated circle.
        points=self.tree.data
        points=points[(np.abs(points[:,0])<3.) & (np.abs(points[:,1])<3.)]
        if not len(points): return None
        def clearance(x,y,h):
            dx=points[:,0]-x[...,None]; dy=points[:,1]-y[...,None]
            c=np.cos(h[...,None]); s=np.sin(h[...,None])
            lx=c*dx+s*dy; ly=-s*dx+c*dy
            qx=np.maximum(lx-veh.FRONT_OVERHANG,-veh.REAR_OVERHANG-lx)
            qy=np.abs(ly)-veh.HALF_WIDTH
            return np.min(np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0),axis=-1)
        sideband=(points[:,0]>-veh.REAR_OVERHANG-.1)&(points[:,0]<veh.FRONT_OVERHANG+.2)
        gaps=[np.min(np.abs(points[sideband & (sign*points[:,1]>0),1]),initial=9.)-veh.HALF_WIDTH for sign in (1,-1)]
        near=min(gaps); away=-1 if gaps[0]<gaps[1] else 1
        if self.escape_side and (near>.35 or t>self.escape_until):
            self.escape_side=0; self.escape_since=None; self.escape_cooldown=t+.5
        if not self.escape_side:
            if near<.20 and v<.35 and t>=self.escape_cooldown:
                if self.escape_since is None: self.escape_since=t
                if t-self.escape_since>=.5:
                    self.escape_side=away; self.escape_until=t+2.0
            else: self.escape_since=None
        if not self.escape_side: return None
        self.side=0; self.until=0.
        self.mode='WALL_ESCAPE'
        # Include actual rate-limited steering; do not command an unchecked arc.
        u=np.unique(np.clip(np.linspace(-veh.MAX_STEER,veh.MAX_STEER,17),previous-veh.MAX_STEER_RATE*dt,previous+veh.MAX_STEER_RATE*dt))
        dist=np.arange(.05,.81,.05)
        x,y,h=self.arc(u[:,None],dist[None,:]); d=clearance(x,y,h)
        initial=float(clearance(np.array(0.),np.array(0.),np.array(0.)))
        # Permit escape from a small margin, but never predicted penetration.
        safe=(d>=max(.015,min(.06,initial-.005))).all(axis=1)
        # Verify newly occupied front edge using current/recent observations.
        front=np.stack((x+veh.FRONT_OVERHANG*np.cos(h),y+veh.FRONT_OVERHANG*np.sin(h)),axis=-1)
        probes=np.stack([front+np.stack((-np.sin(h)*o,np.cos(h)*o),axis=-1) for o in (-veh.HALF_WIDTH,0.,veh.HALF_WIDTH)],axis=-2)
        safe &= self.visible(probes.reshape(-1,2),pose,self.history+[self.scan]).reshape(len(u),-1).all(axis=1)
        gain=d[:,-1]-initial
        safe &= (gain>.025)&(self.escape_side*y[:,-1]>0)
        if not safe.any(): return None
        j=int(np.argmax(np.where(safe,2*gain+self.escape_side*y[:,-1]-.05*np.abs(u-previous),-np.inf)))
        return float(u[j]),float(np.clip(.4+gain[j],.4,.8))

    def reverse(self,pose,previous,dt):
        self.mode='SMART_RECOVERY'
        # Reverse only into observed free space; unseen rear space is not clear.
        candidates=np.linspace(-veh.MAX_STEER,veh.MAX_STEER,13)
        candidates=np.unique(np.clip(candidates,previous-veh.MAX_STEER_RATE*dt,previous+veh.MAX_STEER_RATE*dt))
        dist=-np.arange(.05,.81,.05); x,y,h=self.arc(candidates[:,None],dist[None,:]); centers=self.centers(x,y,h)
        d=self.tree.query(centers.reshape(-1,2))[0].reshape(len(candidates),-1,2).min(axis=2)
        # Check rear bumper and both sides using recent scans as well.
        rear=np.stack((x-.16*np.cos(h),y-.16*np.sin(h)),axis=-1)
        probes=np.stack([rear+np.stack((-np.sin(h)*o,np.cos(h)*o),axis=-1) for o in (-.18,0.,.18)],axis=-2)
        seen=self.visible(probes.reshape(-1,2),pose,self.history+[self.scan]).reshape(len(candidates),-1,3).all(axis=2)
        bad=(d<.25)|~seen; free=np.where(bad.any(axis=1),np.argmax(bad,axis=1)*.05,.8)
        score=free+.18*self.side*(-candidates)-.04*np.abs(candidates-self.last_reverse)
        j=int(np.argmax(score)); self.last_reverse=float(candidates[j])
        return self.last_reverse, -min(.65,max(0.,(free[j]-.12)*2.))
