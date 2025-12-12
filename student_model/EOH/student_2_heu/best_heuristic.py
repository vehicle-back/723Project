import numpy as np
def score(td):
    B, N = td['demand'].shape
    rem_cap = td['vehicle_capacity'] - td['used_capacity']
    dist = td['distances']
    demand = td['demand']
    tw_start = td['time_windows'][:,:,0].astype(np.float32)
    tw_end = td['time_windows'][:,:,1].astype(np.float32)
    cur_time = td['current_time']
    travel_time = td['durations']
    arrive_time = cur_time + travel_time
    within_cap = demand <= rem_cap
    within_tw = (arrive_time <= tw_end) & (arrive_time >= tw_start)
    waiting_time = np.maximum(tw_start - arrive_time, 0)
    feasible = within_cap & within_tw
    score = np.where(feasible, dist + waiting_time, 1e9)
    return score