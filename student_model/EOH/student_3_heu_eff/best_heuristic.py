import numpy as np
def score(td):
    B,N = td['demand'].shape
    used = td['used_capacity']
    cap = td['vehicle_capacity']
    rem_cap = cap - used
    tw_start = td['time_windows'][:,:,0].astype(np.float32)
    tw_end = td['time_windows'][:,:,1].astype(np.float32)
    demand = td['demand']
    cur_time = td['current_time']
    dist = td['distances']
    dur = td['durations']
    earliest_close = tw_end
    feasible_capacity = demand <= rem_cap
    arrival_time = cur_time + dur
    feasible_time = arrival_time <= tw_end
    feasible = feasible_capacity & feasible_time
    earliest_close_masked = np.where(feasible, earliest_close, np.inf)
    min_close = np.min(earliest_close_masked, axis=1, keepdims=True)
    close_earliest = earliest_close_masked == min_close
    dist_masked = np.where(close_earliest & feasible, dist, np.inf)
    min_dist = np.min(dist_masked, axis=1, keepdims=True)
    score = np.where(close_earliest & feasible, 1/(1+dist), 0)
    score = score * (earliest_close_masked == min_close)
    return score