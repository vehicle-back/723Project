import numpy as np
def score(td):
    B, N = td['demand'].shape
    rem_cap = td['vehicle_capacity'] - td['used_capacity']
    dist = td['distances']
    dur = td['durations']
    tw_start = td['time_windows'][:,:,0]
    tw_end = td['time_windows'][:,:,1]
    cur_t = td['current_time']
    demand = td['demand']
    arr_time = cur_t + dur
    fits_cap = (demand <= rem_cap)
    fits_tw = (arr_time <= tw_end)
    feasible = fits_cap & fits_tw
    wait = np.maximum(tw_start - arr_time, 0)
    feasible &= (arr_time + wait <= tw_end)
    score = np.where(feasible, -dur - wait, -1e9)
    return score