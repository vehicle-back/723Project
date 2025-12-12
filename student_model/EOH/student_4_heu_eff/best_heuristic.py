import numpy as np
def score(td):
    B,N = td['demand'].shape
    capacity_left = td['vehicle_capacity'] - td['used_capacity']
    close_times = td['time_windows'][:,:,1]
    arrive_times = td['current_time'] + td['durations']
    can_reach = (td['demand'] <= capacity_left) & (arrive_times <= close_times)
    mask = can_reach.astype(np.float32)
    mask[mask==0] = np.nan
    earliest_close = np.nanmin(np.where(mask==1, close_times, np.nan), axis=1, keepdims=True)
    score = np.where((close_times == earliest_close) & can_reach, 1.0, 0.0)
    return score