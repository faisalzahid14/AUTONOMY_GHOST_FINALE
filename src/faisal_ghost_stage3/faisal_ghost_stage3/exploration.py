"""Sensor-only exploration with configurable, physically explicit operating budgets."""
import numpy as np
from .mpc import PredictivePlanner
from .exploration_rollout import rollout

class AdaptiveExplorer(PredictivePlanner):
    def __init__(self,maximum=8.,lateral=3.5,braking=3.5,acceleration=3.,horizon=1.,use_mpc=True):
        values=[maximum,lateral,braking,acceleration]
        if not np.isfinite(values).all() or not (.5<=maximum<=8. and 2.6<=lateral<=5. and 2.5<=braking<=5. and 2.5<=acceleration<=4.):raise ValueError('Invalid exploration budgets')
        super().__init__(maximum,horizon,use_mpc)
        self.local.lateral_budget=self.safe_lateral=lateral
        self.local.braking_budget=self.safe_braking=braking
        self.local.acceleration_budget=self.safe_acceleration=acceleration
        self.mpc.lateral_budget=lateral;self.mpc.braking_budget=braking;self.mpc.acceleration_budget=acceleration
        self.mpc.compiled_rollout=True
        self.local.progress_horizon=5.;self.local.goal_weight=4.
        # Numerical warm-up before subscriptions/motion. No course data or cache.
        controls=np.zeros((2,4,2));controls[:,:,1]=2.
        rollout(controls,np.zeros(20,dtype=np.int64),1.,0.,20,.05,2.,lateral,acceleration,braking)

    def step(self,*args,**kwargs):
        self.debug={}
        return super().step(*args,**kwargs)
