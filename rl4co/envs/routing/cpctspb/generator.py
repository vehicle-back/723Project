from typing import Callable

import torch 

from tensordict.tensordict import TensorDict
from torch.distributions import Uniform

from rl4co.envs.common.utils import Generator, get_sampler
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


MAX_LENGTHS = {20: 2.0, 50: 3.0, 100: 4.0}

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

class CPCTSPBGenerator(Generator):
    """Data generator for the Prize-collecting Traveling Salesman Problem (PCTSP).

    Args:
        num_loc: number of locations (customers) in the VRP, without the depot. (e.g. 10 means 10 locs + 1 depot)
        min_loc: minimum value for the location coordinates
        max_loc: maximum value for the location coordinates
        loc_distribution: distribution for the location coordinates
        depot_distribution: distribution for the depot location. If None, sample the depot from the locations
        min_demand: minimum value for the demand of each customer
        max_demand: maximum value for the demand of each customer
        demand_distribution: distribution for the demand of each customer
        capacity: capacity of the vehicle

    Returns:
        A TensorDict with the following keys:
            locs [batch_size, num_loc, 2]: locations of each city
            depot [batch_size, 2]: location of the depot
            demand [batch_size, num_loc]: demand of each customer
            capacity [batch_size, 1]: capacity of the vehicle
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
        demand_distribution: int | float | type | Callable = Uniform,
        penalty_factor: float = 3.0,
        prize_required: float = 1.0,
        vehicle_capacity: float = 1.0,
        admm: bool = False,
        capacity: float = None,
        **kwargs,
    ):
        self.num_loc = num_loc
        self.min_loc = min_loc
        self.max_loc = max_loc
        self.penalty_fctor = penalty_factor
        self.prize_required = prize_required

        self.min_demand = min_demand
        self.max_demand = max_demand
        self.vehicle_capacity = vehicle_capacity
        self.admm = admm
        self.num_b_loc = num_b_loc
        self.num_l_loc = num_loc - num_b_loc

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
        if kwargs.get("demand_sampler", None) is not None:
            self.demand_sampler = kwargs["demand_sampler"]
        else:
            self.demand_sampler = get_sampler(
                "demand", demand_distribution, min_demand - 1, max_demand - 1, **kwargs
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

        # Prize distribution
        self.deterministic_prize_sampler = get_sampler(
            "deterministric_prize", "uniform", 0.0, 4.0 / self.num_loc, **kwargs
        )
        self.stochastic_prize_sampler = get_sampler(
            "stochastic_prize", "uniform", 0.0, 2.0, **kwargs
        )

        # For the penalty to make sense it should be not too large (in which case all nodes will be visited) nor too small
        # so we want the objective term to be approximately equal to the length of the tour, which we estimate with half
        # of the nodes by half of the tour length (which is very rough but similar to op)
        # This means that the sum of penalties for all nodes will be approximately equal to the tour length (on average)
        # The expected total (uniform) penalty of half of the nodes (since approx half will be visited by the constraint)
        # is (n / 2) / 2 = n / 4 so divide by this means multiply by 4 / n,
        # However instead of 4 we use penalty_factor (3 works well) so we can make them larger or smaller
        self.max_penalty = kwargs.get("max_penalty", None)
        if self.max_penalty is None:  # If not provided, use the default max penalty
            self.max_penalty = MAX_LENGTHS.get(num_loc, None)
        if (
            self.max_penalty is None
        ):  # If not in the table keys, find the closest number of nodes as the key
            closest_num_loc = min(MAX_LENGTHS.keys(), key=lambda x: abs(x - num_loc))
            self.max_penalty = MAX_LENGTHS[closest_num_loc]
            log.warning(
                f"The max penalty for {num_loc} locations is not defined. Using the closest max penalty: {self.max_penalty}\
                    with {closest_num_loc} locations."
            )

        # Adjust as in Kool et al. (2019)
        self.max_penalty *= penalty_factor / self.num_loc
        self.penalty_sampler = get_sampler(
            "penalty", "uniform", 0.0, self.max_penalty, **kwargs
        )

    def _sample_admm_terms(
        self,
        batch_size: int,
        num_nodes: int,
        rho_range=(0.01, 0.05),
        lambda_K: int = 50,
        device: str = "cpu",
    ):
        """
        随机生成一批 ADMM 相关的量 (一个 batch 共用一个 rho)，
        不同 batch 的 served_time 分布不同：
            - 有的 batch 像 early 阶段（大部分 0）
            - 有的像 mid（0/1 混合）
            - 有的像 late（大部分 1）

        返回:
            rho:             [*batch_size, 1]
            served_time:     [*batch_size, N]
            lambda:          [*batch_size, N]
            admm_price:      [*batch_size, N]
            lagrangian_price:[*batch_size, N]
        """
        import torch
        from math import prod

        # Support both scalar and multi-dimensional batch_size
        if isinstance(batch_size, torch.Size):
            batch_shape = tuple(batch_size)
        elif isinstance(batch_size, (list, tuple)):
            batch_shape = tuple(batch_size)
        else:
            batch_shape = (int(batch_size),)

        B = int(prod(batch_shape))
        N = num_nodes

        # 1) 每个 batch 一个 rho ∈ [rho_min, rho_max] -> [B, 1]
        rho_min, rho_max = rho_range
        rho = torch.rand(B, 1, device=device) * (rho_max - rho_min) + rho_min  # U[rho_min, rho_max]

        # 2) 定义三个“阶段”的 bias（形状只是趋势，不是确定 probs）
        #    对应 served_time ∈ {0,1,2,3}
        bias_early = torch.tensor([3.0, 2.0, 1.0, 1.0], device=device)  # 偏向 0（早期：大部分未服务）
        bias_mid   = torch.tensor([2.0, 3.0, 1.5, 1.0], device=device)  # 0/1 混合，1 稍多
        bias_late  = torch.tensor([1.0, 4.0, 2.0, 1.0], device=device)  # 偏向 1（后期：大部分已服务）
        bias_all   = torch.stack([bias_early, bias_mid, bias_late], dim=0)  # [3, 4]

        # 3) 每个 batch 单独决定自己是 early/mid/late，然后随机出自己的 probs，再 sample served_time
        phase_cat = torch.distributions.Categorical(
            probs=torch.ones(3, device=device) / 3.0  # 每个 phase 概率 1/3，你也可以改
        )

        served_time = torch.empty(B, N, dtype=torch.long, device=device)

        for b in range(B):
            phase = phase_cat.sample()  # 0=early, 1=mid, 2=late

            # 随机 base * bias -> probs_b
            base = torch.rand(4, device=device)           # [4]
            probs_b = base * bias_all[phase]              # [4]
            probs_b = probs_b / probs_b.sum()             # 归一化成概率

            cat_b = torch.distributions.Categorical(probs=probs_b)
            served_time[b] = cat_b.sample((N,))           # [N], 值在 {0,1,2,3}

        # 4) lambda: [B, N]，k ∈ [-K, K], lambda = k * rho
        k = torch.randint(low=-lambda_K, high=lambda_K + 1, size=(B, N), device=device)
        lam = k.float() * rho  # [B,N] * [B,1] 广播 -> [B,N]

        # 5) admm_price = lambda + 0.5 * rho * (1 - 2 * served_time)
        rho_bn = rho.expand(B, N)  # [B,1] -> [B,N]
        served_f = served_time.float()
        admm_price = lam + 0.5 * rho_bn * (1.0 - 2.0 * served_f)

        # 6) 纯拉格朗日项: λ_i (1 - t_i)
        lagrangian_price = lam * (1.0 - served_f)

        # Reshape back to the original batch shape
        rho = rho.view(*batch_shape, 1)
        served_time = served_time.view(*batch_shape, N)
        lam = lam.view(*batch_shape, N)
        admm_price = admm_price.view(*batch_shape, N)
        lagrangian_price = lagrangian_price.view(*batch_shape, N)

        return {
            "rho": rho,                       # [*batch_size, 1]
            "served_time": served_time,       # [*batch_size, N], long
            "lambda": lam,                    # [*batch_size, N], float
            "admm_price": admm_price,         # [*batch_size, N], float
            "lagrangian_price": lagrangian_price,  # [*batch_size, N], float
        }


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
        demand = self.demand_sampler.sample((*batch_size, self.num_loc))
        demand = (demand.int() + 1).float()

        # Sample capacities
        capacity = torch.full((*batch_size, 1), self.capacity)

        lb_mask = torch.zeros((*batch_size, self.num_loc), dtype=torch.uint8)
        lb_mask[..., -self.num_b_loc :] = 1


        # Sample penalty
        if self.admm:
            penalty = self._sample_admm_terms(batch_size, self.num_loc)["admm_price"] # self.penalty_sampler.sample((*batch_size, self.num_loc))
        else:
            penalty = self._sample_admm_terms(batch_size, self.num_loc)["lagrangian_price"]
        # Take uniform prizes
        # Now expectation is 0.5 so expected total prize is n / 2, we want to force to visit approximately half of the nodes
        # so the constraint will be that total prize >= (n / 2) / 2 = n / 4
        # equivalently, we divide all prizes by n / 4 and the total prize should be >= 1
        #deterministic_prize = self.deterministic_prize_sampler.sample(
        #    (*batch_size, self.num_loc)
        #)

        # In the deterministic setting, the stochastic_prize is not used and the deterministic prize is known
        # In the stochastic setting, the deterministic prize is the expected prize and is known up front but the
        # stochastic prize is only revealed once the node is visited
        # Stochastic prize is between (0, 2 * expected_prize) such that E(stochastic prize) = E(deterministic_prize)
        #stochastic_prize = (
        #    self.stochastic_prize_sampler.sample((*batch_size, self.num_loc))
        #    * deterministic_prize
        #)

        return TensorDict(
            {
                "locs": locs,
                "depot": depot,
                "demand": demand / self.capacity,
                "capacity": capacity,
                "penalty": penalty,
                "lb_mask": lb_mask,
                # "deterministic_prize": deterministic_prize,
                # "stochastic_prize": stochastic_prize,
            },
            batch_size=batch_size,
        )
