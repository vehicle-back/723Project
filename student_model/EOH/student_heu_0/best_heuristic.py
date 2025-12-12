import numpy as np

def score(td):
    B, N = td['demand'].shape
    remaining_capacity = td['vehicle_capacity'] - td['used_capacity']
    demand = td['demand']
    current_time = td['current_time']
    time_windows = td['time_windows']
    distances = td['distances']
    slack = time_windows[:,:,1] - (current_time + td['durations'])
    slack = np.maximum(slack, 0)
    demand_ratio = demand / (remaining_capacity + 1e-8)
    score = demand_ratio - 0.1 * slack - 0.5 * distances
    return score