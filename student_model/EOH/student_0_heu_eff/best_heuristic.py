import numpy as np
def score(td):
    B, N = td['distances'].shape
    rem_cap = td['vehicle_capacity'][:,0] - td['used_capacity'][:,0]
    dist = td['distances']
    demand = td['demand']
    tw_start = td['time_windows'][:,:,0].astype(np.float32)
    tw_end = td['time_windows'][:,:,1].astype(np.float32)
    cur_time = td['current_time'][:,0]
    durations = td['durations']
    feasible_demand = demand <= rem_cap[:,None]
    arrival_time = cur_time[:,None] + durations
    feasible_tw = (arrival_time <= tw_end) & (arrival_time >= tw_start*0.7)
    feasible = feasible_demand & feasible_tw
    score = np.where(feasible, 1/(dist+1e-6), 0)
    return score