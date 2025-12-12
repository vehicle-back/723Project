from typing import Callable

import torch

from tensordict.tensordict import TensorDict
from torch.distributions import Uniform

from rl4co.envs.common.utils import Generator, get_sampler
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


# From Kool et al. 2019, Hottung et al. 2022, Kim et al. 2023
CAPACITIES = {
    10: 20.0,
    15: 25.0,
    20: 30.0,
    30: 33.0,
    40: 37.0,
    50: 40.0,
    60: 43.0,
    75: 45.0,
    100: 50.0,
    125: 55.0,
    150: 60.0,
    200: 70.0,
    500: 100.0,
    1000: 150.0,
}


class CVRPBGenerator(Generator):
    """Data generator for the Capacitated Vehicle Routing Problem (CVRP).

    Args:
        num_loc: number of locations (cities) in the VRP, without the depot. (e.g. 10 means 10 locs + 1 depot)
        num_b_loc: number of backhual locations
        min_loc: minimum value for the location coordinates
        max_loc: maximum value for the location coordinates
        loc_distribution: distribution for the location coordinates
        depot_distribution: distribution for the depot location. If None, sample the depot from the locations
        min_demand: minimum value for the demand of each customer
        max_demand: maximum value for the demand of each customer
        min_b_demand / max_b_demand: minimum/maximum value for the demand of backhaul customer
        demand_distribution: distribution for the demand of linehaul customer
        b_demand_distribution: distribution for the demand of backhaul customer
        capacity: capacity of the vehicle

    Returns:
        A TensorDict with the following keys:
            locs [batch_size, num_loc, 2]: locations of each customer
            depot [batch_size, 2]: location of the depot
            demand [batch_size, num_loc]: demand of each customer
            capacity [batch_size]: capacity of the vehicle
    """

    def __init__(
        self,
        num_loc: int = 20,
        num_b_loc: int = 10,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: int | float | str | type | Callable = Uniform,
        depot_distribution: int | float | str | type | Callable = None,
        min_demand: int = 1,
        max_demand: int = 10,
        min_b_demand: int = 1,
        max_b_demand: int = 10,
        demand_distribution: int | float | type | Callable = Uniform,
        b_demand_distribution: int | float | str | type | Callable = Uniform,
        vehicle_capacity: float = 1.0,
        capacity: float = None,
        **kwargs,
    ):
        self.num_loc = num_loc
        self.num_b_loc = num_b_loc
        self.num_l_loc = num_loc - num_b_loc

        self.min_loc = min_loc
        self.max_loc = max_loc
        self.min_demand = min_demand
        self.max_demand = max_demand
        self.min_b_demand = min_b_demand
        self.max_b_demand = max_b_demand

        self.vehicle_capacity = vehicle_capacity

        # Location distribution
        if kwargs.get("loc_sampler", None) is not None:
            self.loc_sampler = kwargs["loc_sampler"]
        else:
            self.loc_sampler = get_sampler(
                "loc", loc_distribution, min_loc, max_loc, **kwargs
            )

        # Depot distribution
        if kwargs.get("depot_sampler", None) is not None:
            self.depot_sampler = kwargs["depot_sampler"]
        else:
            self.depot_sampler = (
                get_sampler("depot", depot_distribution, min_loc, max_loc, **kwargs)
                if depot_distribution is not None
                else None
            )

        # Demand distribution
        #if kwargs.get("demand_sampler", None) is not None:
        #    self.demand_sampler = kwargs["demand_sampler"]
        #else:
        #    self.demand_sampler = get_sampler(
        #        "demand", demand_distribution, min_demand - 1, max_demand - 1, **kwargs
        #    )
        if kwargs.get("demand_sampler", None) is not None:
            self.demand_sampler = kwargs["demand_sampler"]
        else:
            self.demand_sampler = get_sampler(
                "demand",
                demand_distribution,
                min_demand - 1,
                max_demand - 1,
                **kwargs,
            )
        
        if kwargs.get("b_demand_sampler", None) is not None:
            self.b_demand_sampler = kwargs["b_demand_sampler"]
        else:
            self.b_demand_sampler = get_sampler(
                "b_demand",
                b_demand_distribution,
                min_b_demand - 1,
                max_b_demand - 1,
                **kwargs,
            )

        # Capacity
        if (
            capacity is None
        ):  # If not provided, use the default capacity from Kool et al. 2019
            capacity = CAPACITIES.get(num_loc, None)
        if (
            capacity is None
        ):  # If not in the table keys, find the closest number of nodes as the key
            closest_num_loc = min(CAPACITIES.keys(), key=lambda x: abs(x - num_loc))
            capacity = CAPACITIES[closest_num_loc]
            log.warning(
                f"The capacity capacity for {num_loc} locations is not defined. Using the closest capacity: {capacity}\
                    with {closest_num_loc} locations."
            )
        self.capacity = capacity

    def _generate(self, batch_size) -> TensorDict:

        # Sample locations: depot and customers
        if self.depot_sampler is not None:
            depot = self.depot_sampler.sample((*batch_size, 2))
            locs = self.loc_sampler.sample((*batch_size, self.num_loc, 2))
        else:
            # if depot_sampler is None, sample the depot from the locations
            locs = self.loc_sampler.sample((*batch_size, self.num_loc + 1, 2))
            depot = locs[..., 0, :]
            locs = locs[..., 1:, :]

        # Sample demands
        # demand = self.demand_sampler.sample((*batch_size, self.num_loc))
        # demand = (demand.int() + 1).float()
        linehaul_demand = self.demand_sampler.sample(
            (*batch_size, self.num_l_loc)
        )
        linehaul_demand = (linehaul_demand.int() + 1).float()

        backhaul_demand = self.b_demand_sampler.sample(
            (*batch_size, self.num_b_loc)
        )
        backhaul_demand = (backhaul_demand.int() + 1).float()
        demand = torch.cat([linehaul_demand, backhaul_demand], dim=-1)

        lb_mask = torch.zeros((*batch_size, self.num_loc), dtype=torch.uint8)
        lb_mask[..., -self.num_b_loc :] = 1

        # Sample capacities
        capacity = torch.full((*batch_size, 1), self.capacity)

        return TensorDict(
            {
                "locs": locs,
                "depot": depot,
                "demand": demand / self.capacity,
                "capacity": capacity,
                "lb_mask": lb_mask,
            },
            batch_size=batch_size,
        )
