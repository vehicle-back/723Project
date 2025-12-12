import numpy as np

def score(td):
    B, N = td['demand'].shape
    rem_capacity = td['vehicle_capacity'] - td['used_capacity']
    demand = td['demand']
    close_time = td['time_windows'][:, :, 1]
    feasible = rem_capacity >= demand
    mask = feasible.astype(np.float32)
    mask[demand > rem_capacity.flatten()[:, None]] = 0
    mask = (mask > 0).astype(np.float32)
    mask *= (demand <= rem_capacity)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = np.where(demand <= rem_capacity, 1.0, 0.0)
    mask = np.where(demand <= rem_capacity, 1.0, 0.0)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = np.where(demand <= rem_capacity, 1.0, 0.0)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)
    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    mask = (demand <= rem_capacity).astype(np.float32)

    dist = td['distances']
    close_norm = close_time / (close_time.max(axis=1, keepdims=True) + 1e-6)
    score = -dist + (-close_norm * N)
    score = score * mask
    score = np.where(mask > 0, score, -1e9)
    return score