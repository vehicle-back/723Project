import numpy as np
def score(td):
    B,N = td['demand'].shape
    demand = td['demand']
    used = td['used_capacity']
    cap = td['vehicle_capacity']
    dist = td['distances']
    tw_start = td['time_windows'][:,:,0].astype(np.float32)
    tw_end = td['time_windows'][:,:,1].astype(np.float32)
    cur_t = td['current_time']
    cap_left = cap - used
    feasible = (demand <= cap_left)
    wait = np.maximum(0, tw_start - (cur_t + dist))
    late = np.maximum(0, (cur_t + dist) - tw_end)
    penalty = wait + 10*late + 0.1*demand
    score = np.where(feasible, -0.6*dist -0.3*penalty -0.1*demand, -np.inf)
    return score