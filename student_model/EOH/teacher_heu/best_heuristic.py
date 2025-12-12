import numpy as np
def score(td):
    B,N = td['demand'].shape
    used = td['used_capacity']  # (B,1)
    cap = td['vehicle_capacity']  # (B,1)
    demand = td['demand']  # (B,N)
    dur = td['durations']  # (B,N)
    tw = td['time_windows']  # (B,N,2)
    ct = td['current_time']  # (B,1)
    dist = td['distances']  # (B,N)
    current = td['current_loc']  # (B,2)
    # Capacity feasibility: demand + used_capacity <= vehicle_capacity
    cap_feas = (demand + used) <= cap  # (B,N)
    # Arrival time = current_time + durations
    arrival = ct + dur  # (B,N)
    tw_start = tw[:,:,0]
    tw_end = tw[:,:,1]
    # Time window feasibility: arrival >= start and arrival <= end
    tw_feas = (arrival >= tw_start) & (arrival <= tw_end)  # (B,N)
    feas = cap_feas & tw_feas
    # Avoid depot node (index 0) since presumably it's not a customer to visit next
    feas[:,0] = False
    ratio = np.where(feas, demand/dur, 0)
    return ratio