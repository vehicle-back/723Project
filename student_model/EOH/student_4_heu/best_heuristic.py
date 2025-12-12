import numpy as np
def score(td):
    B, N = td['demand'].shape
    remaining_capacity = td['vehicle_capacity'] - td['used_capacity']  # (B,1)
    demand = td['demand']  # (B,N)
    capacity_mask = demand <= remaining_capacity  # (B,N)
    close_times = td['time_windows'][:,:,1]  # (B,N)
    distances = td['distances']  # (B,N)
    very_large = 1e6
    mask = ~capacity_mask
    close_times_masked = np.where(mask, very_large, close_times)
    dist_masked = np.where(mask, very_large, distances)
    min_close = np.min(close_times_masked, axis=1, keepdims=True)
    close_mask = close_times_masked == min_close
    close_masked_dist = np.where(close_mask, dist_masked, very_large)
    min_dist = np.min(close_masked_dist, axis=1, keepdims=True)
    score = np.where(close_mask & (dist_masked == min_dist), 1.0, 0.0)
    return score