import numpy as np

def score(td):
    B, N = td['demand'].shape
    remaining_capacity = td['vehicle_capacity'] - td['used_capacity']
    demand = td['demand']
    capacity_mask = (demand <= remaining_capacity)
    closing_times = td['time_windows'][:, :, 1]
    distances = td['distances']
    mask = capacity_mask.copy()
    mask[distances == 0] = False
    inf = 1e9
    closing_times_masked = np.where(mask, closing_times, inf)
    min_close = np.min(closing_times_masked, axis=1, keepdims=True)
    earliest_close_mask = (closing_times_masked == min_close)
    distances_masked = np.where(earliest_close_mask, distances, inf)
    min_dist = np.min(distances_masked, axis=1, keepdims=True)
    score = np.where(earliest_close_mask & (distances == min_dist), 1.0, 0.0)
    return score