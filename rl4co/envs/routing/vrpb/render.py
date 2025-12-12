import matplotlib.pyplot as plt
import numpy as np
import torch

from matplotlib import cm, colormaps

from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


def render(td, actions=None, ax=None, skip_depot=True, integer_demands=True):
    """
    VRPB render (同第一个函数的接口风格):
    - depot: 方块
    - linehaul (lb_mask == 0): 实心圆
    - backhaul (lb_mask == 1): 叉号
    - 每个点上方 demand bar + 文本
    - 每条 route 用不同颜色；文本显示 num_route
    - skip_depot 控制是否画经过 depot 的边
    - integer_demands 控制是否显示整数需求
    """
    # --------- 准备 actions ----------
    if actions is None:
        actions = td.get("action", None)
    if actions is None:
        raise ValueError("render expects `actions` either as argument or in td['action'].")

    # 在统计 route 数之前先取 device
    device = getattr(td, "device", getattr(actions, "device", "cpu"))
    # 统计 route 数量（使用原来的工具函数）
    # num_route = VRPBEnv._count_route_number(actions[None, ...], device).item()

    # --------- colormap ----------
    num_routine = (actions == 0).sum().item() + 2
    base = colormaps["nipy_spectral"]
    color_list = base(np.linspace(0, 1, num_routine))
    cmap_name = base.name + str(num_routine)
    out = base.from_list(cmap_name, color_list, num_routine)

    # --------- 准备画布 ----------
    if ax is None:
        _, ax = plt.subplots()

    # 全部挪到 CPU
    td = td.detach().cpu()
    actions = actions.detach().cpu()

    # 如果有 batch 维，只画第一个
    if td.batch_size != torch.Size([]):
        td = td[0]
        actions = actions[0]

    locs = td["locs"]  # [N+1, 2]

    # demand 缩放（沿用你第二个版本的写法）
    scale_demand = CAPACITIES.get(locs.size(-2) - 1, 1)
    demands = td["demand"] * scale_demand  # [N]

    # 在头尾补 depot，便于画 route
    actions = torch.cat(
        [
            torch.tensor([0], dtype=actions.dtype),
            actions,
            torch.tensor([0], dtype=actions.dtype),
        ]
    )

    # 如果后面要根据 actions 排序 locs，可以在这里改；目前保持原 locs 顺序
    if actions is None:
        log.warning("No action in TensorDict, rendering unsorted locs")

    x, y = locs[:, 0], locs[:, 1]

    # --------- 画 depot ----------
    ax.scatter(
        locs[0, 0],
        locs[0, 1],
        edgecolors=cm.Set2(2),
        facecolors="none",
        s=100,
        linewidths=2,
        marker="s",
        alpha=1,
    )

    # --------- 画 linehaul / backhaul 节点 ----------
    # td["lb_mask"]: 0 = linehaul, 1 = backhaul，长度 N（不含 depot）
    lb_mask = td["lb_mask"].bool()  # True = backhaul, False = linehaul

    # linehaul: 实心圆
    ax.scatter(
        x[1:][~lb_mask],
        y[1:][~lb_mask],
        edgecolors=cm.Set2(0),
        facecolors=cm.Set2(0),
        s=50,
        linewidths=2,
        marker="o",
        alpha=1,
        label="linehaul",
    )

    # backhaul: 叉号
    ax.scatter(
        x[1:][lb_mask],
        y[1:][lb_mask],
        edgecolors=cm.Set2(4),
        facecolors=cm.Set2(4),
        s=50,
        linewidths=2,
        marker="x",
        alpha=1,
        label="backhaul",
    )

    # --------- 画 demand bar ----------
    for node_idx in range(1, len(locs)):
        ax.add_patch(
            plt.Rectangle(
                (locs[node_idx, 0] - 0.005, locs[node_idx, 1] + 0.015),
                0.01,
                demands[node_idx - 1] / (scale_demand * 10),
                edgecolor=cm.Set2(0),
                facecolor=cm.Set2(0),
                fill=True,
            )
        )

    # --------- 写 demand 文本 ----------
    for node_idx in range(1, len(locs)):
        if integer_demands:
            demand_text = f"{demands[node_idx - 1].int().item()}"
        else:
            demand_text = f"{demands[node_idx - 1].item():.2f}"

        ax.text(
            locs[node_idx, 0],
            locs[node_idx, 1] - 0.025,
            demand_text,
            horizontalalignment="center",
            verticalalignment="top",
            fontsize=10,
            color=cm.Set2(0),
        )

    # --------- 写 depot 文本 ----------
    ax.text(
        locs[0, 0],
        locs[0, 1] - 0.025,
        "Depot",
        horizontalalignment="center",
        verticalalignment="top",
        fontsize=10,
        color=cm.Set2(2),
    )

    # --------- 画 actions 边 ----------
    color_idx = 0
    for action_idx in range(len(actions) - 1):
        if actions[action_idx] == 0:
            color_idx += 1
        from_id = actions[action_idx].item()
        to_id = actions[action_idx + 1].item()

        # 是否跳过经过 depot 的边
        if skip_depot and (from_id == 0 or to_id == 0):
            continue

        from_loc = locs[from_id]
        to_loc = locs[to_id]

        ax.plot(
            [from_loc[0], to_loc[0]],
            [from_loc[1], to_loc[1]],
            color=out(color_idx),
            lw=1,
        )
        ax.annotate(
            "",
            xy=(to_loc[0], to_loc[1]),
            xytext=(from_loc[0], from_loc[1]),
            arrowprops=dict(arrowstyle="-|>", color=out(color_idx)),
            size=15,
            annotation_clip=False,
        )

    ax.legend()

    return ax

