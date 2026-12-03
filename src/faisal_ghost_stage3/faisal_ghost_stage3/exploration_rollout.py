"""Cache-free equivalent of the existing exploration MPC particle rollout."""
import math
import numpy as np
from numba import njit

@njit(cache=False,nogil=True)
def rollout(controls,blocks,speed,steering,steps,dt,speed_cap,lateral,acceleration,braking):
    count=len(controls);trajectory=np.zeros((count,steps,3));cost=np.zeros(count)
    for i in range(count):
        x=y=yaw=0.;v=max(0.,speed);delta=steering;command_delta=steering
        for j in range(steps):
            u=controls[i,blocks[j]];previous=command_delta
            command_delta+=max(-1.5*dt,min(1.5*dt,u[0]-command_delta))
            delta+=max(-3.,min(3.,8.*(command_delta-delta)))*dt
            v+=max(-braking,min(acceleration,7.*(u[1]-v)))*dt
            omega=v*math.tan(delta)/.33
            x+=v*math.cos(yaw+.5*omega*dt)*dt;y+=v*math.sin(yaw+.5*omega*dt)*dt;yaw+=omega*dt
            trajectory[i,j,0]=x;trajectory[i,j,1]=y;trajectory[i,j,2]=yaw
            cost[i]+=.8*(v-speed_cap)**2+12*(command_delta-previous)**2+10*max(abs(v*omega)-lateral,0.)**2
    return trajectory,cost
