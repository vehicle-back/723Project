import numpy as np

def score(td):
    B, N = td['demand'].shape
    remaining_capacity = td['vehicle_capacity'] - td['used_capacity']
    demand = td['demand']
    current_time = td['current_time']
    time_windows = td['time_windows']
    distances = td['distances']
    tw_end = time_windows[:, :, 1]
    feasible_capacity = demand <= remaining_capacity
    feasible_time = (current_time <= tw_end)
    feasible = feasible_capacity & feasible_time
    feasible_mask = feasible.astype(float)
    earliest_closing = np.where(feasible, tw_end, 1e9)
    earliest_closing_min = np.min(earliest_closing, axis=1, keepdims=True)
    earliest_close_score = earliest_closing_min / (earliest_closing + 1e-9)
    dist_score = 1 / (distances + 1e-9)
    score = feasible_mask * earliest_close_score * dist_score
    return score