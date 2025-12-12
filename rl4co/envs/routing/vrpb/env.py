from typing import Optional

import torch

from tensordict.tensordict import TensorDict
from torchrl.data import Bounded, Composite, Unbounded, UnboundedDiscreteTensorSpec

from rl4co.data.utils import load_npz_to_tensordict
from rl4co.envs.common.base import RL4COEnvBase
from rl4co.utils.ops import gather_by_index, get_tour_length
from rl4co.utils.pylogger import get_pylogger

from .generator import CVRPBGenerator

#try:
#    from .local_search import local_search
#except:  # In case when we fail to build HGS
local_search = None
from .render import render

log = get_pylogger(__name__)


class VRPBEnv(RL4COEnvBase):
    """Capacitated Vehicle Routing Problem (CVRP) environment.
    At each step, the agent chooses a customer to visit depending on the current location and the remaining capacity.
    When the agent visits a customer, the remaining capacity is updated. If the remaining capacity is not enough to
    visit any customer, the agent must go back to the depot. The reward is 0 unless the agent visits all the cities.
    In that case, the reward is (-)length of the path: maximizing the reward is equivalent to minimizing the path length.

    Observations:
        - location of the depot.
        - locations and demand of each customer.
        - current location of the vehicle.
        - the remaining customer of the vehicle,

    Constraints:
        - the tour starts and ends at the depot.
        - each customer must be visited exactly once.
        - the vehicle cannot visit customers exceed the remaining capacity.
        - the vehicle can return to the depot to refill the capacity.

    Finish Condition:
        - the vehicle has visited all customers and returned to the depot.

    Reward:
        - (minus) the negative length of the path.

    Args:
        generator: CVRPBGenerator instance as the data generator
        generator_params: parameters for the generator
    """

    name = "vrpb"

    def __init__(
        self,
        generator: CVRPBGenerator = None,
        generator_params: dict = {},
        **kwargs,
    ):
        super().__init__(**kwargs)
        if generator is None:
            generator = CVRPBGenerator(**generator_params)
        self.generator = generator
        # expose generator attributes used in step/reset/spec
        self.vehicle_capacity = generator.vehicle_capacity
        self.num_l_loc = getattr(generator, "num_l_loc", generator.num_loc)
        self._make_spec(self.generator)

    def _step(self, td: TensorDict) -> TensorDict:
        current_node = td["action"][:, None]  # Add dimension for step
        n_loc = td["demand"].size(-1)  # Excludes depot

        # edit >>>>>
        last_step_staus = td["status"]
        current_status = current_node > self.num_l_loc # not -1 or use >= here, due to depot is 0
                                                       # 1 means in backhaul, 0 means in linehaul or depot
        change_to_b_status = current_status & ~ last_step_staus
                                    # 1 means in this step, we change from linehaul/depot to backhaul, 0 otherwise
        # edit <<<<<

        # Not selected_demand is demand of first node (by clamp) so incorrect for nodes that visit depot!
        selected_demand = gather_by_index(
            td["demand"], torch.clamp(current_node - 1, 0, n_loc - 1), squeeze=False
        )

        # Increase capacity if depot is not visited, otherwise set to 0
        used_capacity = ((td["used_capacity"])*(~change_to_b_status) + selected_demand) * ( # edit
            # if we change to backhaul, it will assume that we finish all in the linehaul
            current_node != 0
        ).float()
        

        # Note: here we do not subtract one as we have to scatter so the first column allows scattering depot
        # Add one dimension since we write a single value
        visited = td["visited"].scatter(-1, current_node[..., None], 1)

        # SECTION: get done
        done = visited.sum(-1) == visited.size(-1)
        reward = torch.zeros_like(done)
    

        td.update(
            {
                "current_node": current_node, # current action node (batch_size, 1)
                "used_capacity": used_capacity, # vehicle used capacity (batch_size, 1)
                "visited": visited, # flag showing whether the node is visited (batch_size, 1, #nodes)
                "reward": reward, # reward for current action (batch_size, 1)
                "done": done, # flag shows current instance is finished (batch_size, 1)
                "status" : current_status # edit
            }
        )
        td.set("action_mask", self.get_action_mask(td))
        return td

    def _reset(
        self,
        td: Optional[TensorDict] = None,
        batch_size: Optional[list] = None,
    ) -> TensorDict:
        if batch_size is None:
            batch_size = self.batch_size if td is None else td["locs"].shape[:-2]
        if td is None or td.is_empty():
            td = self.generate_data(batch_size=batch_size)
        batch_size = [batch_size] if isinstance(batch_size, int) else batch_size

        self.to(td.device)
        
        # Create reset TensorDict
        td_reset = TensorDict(
            {
                "locs": torch.cat((td["depot"][:, None, :], td["locs"]), -2),
                "demand": td["demand"],
                "current_node": torch.zeros(
                    *batch_size, 1, dtype=torch.long, device=self.device
                ),
                "used_capacity": torch.zeros((*batch_size, 1), device=self.device),
                "vehicle_capacity": torch.full(
                    (*batch_size, 1), self.vehicle_capacity, device=self.device
                ),
                "visited": torch.zeros(
                    (*batch_size, 1, td["locs"].shape[-2] + 1),
                    dtype=torch.uint8,
                    device=self.device,
                ),
                # edit >>>>>
                "status": torch.zeros(
                    *batch_size, 1, dtype=torch.bool, device=self.device
                ), # 0 denotes to in linehaul/depot, 1 denotes to in backhual
                "lb_mask": td["lb_mask"]
                # edit <<<<<
            },
            batch_size=batch_size,
        )
        td_reset.set("action_mask", self.get_action_mask(td_reset))
        return td_reset

    @staticmethod
    def get_action_mask(td: TensorDict) -> torch.Tensor:
        
        # For demand steps_dim is inserted by indexing with id, for used_capacity insert node dim for broadcasting
        exceeds_cap = (
            td["demand"][:, None, :] + td["used_capacity"][..., None] > td["vehicle_capacity"][..., None]
        )

        # Nodes that cannot be visited are already visited or too much demand to be served now
        mask_loc = td["visited"][..., 1:].to(exceeds_cap.dtype) | exceeds_cap

        # edit >>>
        # cannot visit linehaul from a backhual point
        backhaul_mask = td["lb_mask"].bool() # 1 means backhual, 0 means linehaul
        linehaul_mask = ~backhaul_mask
        linehaul_exceed_visited = linehaul_mask.reshape(mask_loc.shape) | mask_loc
        mask_loc = torch.where(td["status"].unsqueeze(-1), linehaul_exceed_visited, mask_loc) # status 1 means backhual, cannot visit linehaul
        # cannot visit backhual from the depot
        # depot_mask = backhaul_mask | mask_loc
        # mask_loc = torch.where(td["status"], depot_mask, mask_loc)

        # edit <<<

        # Cannot visit the depot if just visited and still unserved nodes
        mask_depot = (td["current_node"] == 0) & ((mask_loc == 0).int().sum(-1) > 0)
        
        # edit >>>
        inverse_mask = torch.cat((mask_depot[..., None], mask_loc), -1).squeeze(-2)
        # edit <<<
        
        return ~inverse_mask

    def _get_reward(self, td: TensorDict, actions: TensorDict) -> TensorDict:
        # Gather locations in order of tour (add depot since we start and end there)
        locs_ordered = torch.cat(
            [
                td["locs"][..., 0:1, :],  # depot
                gather_by_index(td["locs"], actions),  # order locations
            ],
            dim=1,
        )
        return -get_tour_length(locs_ordered)

    @staticmethod
    def check_solution_validity(td: TensorDict, actions: torch.Tensor):
        """Check that solution is valid: nodes are not visited twice except depot and capacity is not exceeded"""
        # Check if tour is valid, i.e. contain 0 to n-1
        batch_size, graph_size = td["demand"].size()
        sorted_pi = actions.data.sort(1)[0]

        # Sorting it should give all zeros at front and then 1...n
        assert (
            torch.arange(1, graph_size + 1, out=sorted_pi.data.new())
            .view(1, -1)
            .expand(batch_size, graph_size)
            == sorted_pi[:, -graph_size:]
        ).all() and (sorted_pi[:, :-graph_size] == 0).all(), "Invalid tour"
        
        # edit >>>

        # Visiting depot resets capacity so we add demand = -capacity (we make sure it does not become negative)
        # demand_with_depot = torch.cat((-td["vehicle_capacity"], td["demand"]), 1)
        # d = demand_with_depot.gather(1, actions)
        
                #used_cap = torch.zeros_like(td["demand"][:, 0])
        #for i in range(actions.size(1)):
        #    used_cap += d[
        #        :, i
        #    ]  # This will reset/make capacity negative if i == 0, e.g. depot visited
        #    # Cannot use less than 0
        #    used_cap[used_cap < 0] = 0
        #    # assert (used_cap <= td["vehicle_capacity"] + 1e-5).all(), "Used more than capacity" # edit
        
        linehaul_demand = td["demand"] * (1 - td['lb_mask']) 
        backhaul_demand = td["demand"] * (td['lb_mask'])
        linehaul_demand_with_depot = torch.cat((-td["vehicle_capacity"], linehaul_demand), 1)
        backhaul_demand_with_depot = torch.cat((-td["vehicle_capacity"], backhaul_demand), 1)
        linehaul_d = linehaul_demand_with_depot.gather(1, actions)
        backhaul_d = backhaul_demand_with_depot.gather(1, actions)
        
        linehaul_used_cap = torch.zeros_like(td["demand"][:, 0])
        for i in range(actions.size(1)):
            linehaul_used_cap += linehaul_d[
                :, i
            ]  # This will reset/make capacity negative if i == 0, e.g. depot visited
            # Cannot use less than 0
            linehaul_used_cap[linehaul_used_cap < 0] = 0
            assert (linehaul_used_cap <= td["vehicle_capacity"] + 1e-5).all(), f"Used more than capacity in the linehaul trip, is {linehaul_used_cap}"
            
        backhaul_used_cap = torch.zeros_like(td["demand"][:, 0])
        for i in range(actions.size(1)):
            backhaul_used_cap += backhaul_d[
                :, i
            ]  # This will reset/make capacity negative if i == 0, e.g. depot visited
            # Cannot use less than 0
            backhaul_used_cap[backhaul_used_cap < 0] = 0
            assert (backhaul_used_cap <= td["vehicle_capacity"] + 1e-5).all(), "Used more than capacity in the backhaul trip"
            
        if_in_backhaul = torch.zeros(batch_size, dtype=torch.bool, device=td['lb_mask'].device) # if in the backhaul route or not
        depot_mask = (actions == 0)
        valid_indices = actions - 1
        valid_indices[valid_indices < 0] = 0
        linehaul_mask = (actions > 0) & (td['lb_mask'].gather(1, valid_indices) == 0)
        backhaul_mask = (actions > 0) & (td['lb_mask'].gather(1, valid_indices) == 1)
        
        for i in range(actions.size(1)):
            current_in_depot = depot_mask[:, i]
            current_in_linehaul = linehaul_mask[:, i]
            current_in_backhaul = backhaul_mask[:, i]
            if_in_backhaul = torch.where(current_in_depot, torch.tensor(False, dtype=torch.bool), if_in_backhaul) # if visit depot, then not in the backhaul route
            if_in_backhaul = if_in_backhaul | (~if_in_backhaul & current_in_backhaul)
            visit_linehaul_when_in_backhaul = if_in_backhaul &  current_in_linehaul
            assert not visit_linehaul_when_in_backhaul.any(), "Invalid tour, Visit Linehaul From Backhaul Points"
            
        # edit <<<

    @staticmethod
    def load_data(fpath, batch_size=[]):
        """Dataset loading from file
        Normalize demand by capacity to be in [0, 1]
        """
        td_load = load_npz_to_tensordict(fpath)
        td_load.set("demand", td_load["demand"] / td_load["capacity"][:, None])
        #<<<< edit
        td_load.set("locs", td_load["locs"].float())
        td_load.set("depot", td_load["depot"].float())
        td_load.set("lb_mask", td_load["lb_mask"].float())
        td_load.set("capacity", td_load["capacity"].float())
        #<<<<< edit
        return td_load

    def _make_spec(self, generator: CVRPBGenerator):
        self.observation_spec = Composite(
            locs=Bounded(
                low=generator.min_loc,
                high=generator.max_loc,
                shape=(generator.num_loc + 1, 2),
                dtype=torch.float32,
            ),
            current_node=Unbounded(
                shape=(1),
                dtype=torch.int64,
            ),
            lb_mask = UnboundedDiscreteTensorSpec( # edit # the line haul backhaul mask
                shape=(generator.num_loc, 1), # edit
                dtype=torch.bool, # edit
            ), # edit
            demand=Bounded(
                low=-generator.capacity,
                high=generator.max_demand,
                shape=(generator.num_loc + 1, 1),
                dtype=torch.float32,
            ),
            action_mask=Unbounded(
                shape=(generator.num_loc + 1, 1),
                dtype=torch.bool,
            ),
            shape=(),
        )
        self.action_spec = Bounded(
            shape=(1,),
            dtype=torch.int64,
            low=0,
            high=generator.num_loc + 1,
        )
        self.reward_spec = Unbounded(shape=(1,))
        self.done_spec = Unbounded(shape=(1,), dtype=torch.bool)

    def replace_selected_actions(
        self,
        cur_actions: torch.Tensor,
        new_actions: torch.Tensor,
        selection_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Replace selected current actions with updated actions based on `selection_mask`.

        Args:
            cur_actions [batch_size, num_loc]
            new_actions [batch_size, num_loc]
            selection_mask [batch_size,]
        """
        diff_length = cur_actions.size(-1) - new_actions.size(-1)
        if diff_length > 0:
            new_actions = torch.nn.functional.pad(
                new_actions, (0, diff_length, 0, 0), mode="constant", value=0
            )
        elif diff_length < 0:
            cur_actions = torch.nn.functional.pad(
                cur_actions, (0, -diff_length, 0, 0), mode="constant", value=0
            )
        cur_actions[selection_mask] = new_actions[selection_mask]
        return cur_actions

    @staticmethod
    def local_search(td: TensorDict, actions: torch.Tensor, **kwargs) -> torch.Tensor:
        assert (
            local_search is not None
        ), "Cannot import local_search module. Check `rl4co/envs/routing/cvrp/README.md` for instructions to build HGS."
        return local_search(td, actions, **kwargs)

    @staticmethod
    def render(td: TensorDict, actions: torch.Tensor = None, ax=None):
        return render(td, actions, ax)
