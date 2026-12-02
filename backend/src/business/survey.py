from collections import defaultdict

import numpy as np

STAGES = ("实测拟合", "实测盲测", "待补测")
MAX_FIT_POINTS = 400


def validate_row(row):
    depth, floor = row["depth_cm"], row["depth_floor_cm"]
    if row["split"] == "待补测":
        if depth is not None or floor is not None:
            raise ValueError(f"{row['sample_id']} 是待补测点，只登记坐标，不应填写雪深或下限。")
    elif (depth is None) == (floor is None):
        raise ValueError(f"{row['sample_id']} 需填写实测雪深；探杆够不到底时改记雪深下限，二者只填一项。")


def merge_location(records):
    """同点记录按到达顺序归并：迟到实测须达到此前最大下限才采信，冲突记录单独留查。"""
    measured = [record for record in records if record["split"] != "待补测"]
    if not measured:
        return dict(records[0]), []
    kept = dict(measured[0])
    actual = measured[0]["depth_cm"]
    floor = measured[0]["depth_floor_cm"]
    held = []
    for record in measured[1:]:
        depth, bound = record["depth_cm"], record["depth_floor_cm"]
        if depth is not None:
            if floor is not None and depth < floor:
                held.append({**record, "reason": f"迟到实测 {depth} cm 低于此前最大下限 {floor} cm，未采信。"})
            else:
                actual = depth
        elif actual is not None and bound > actual:
            held.append({**record, "reason": f"迟到下限 {bound} cm 高于已采信实测 {actual} cm，未采信。"})
        else:
            floor = bound if floor is None else max(floor, bound)
    kept["depth_cm"] = actual
    kept["depth_floor_cm"] = None if actual is not None else floor
    return kept, held


def map_points(rows):
    campaigns = {row["survey_round"] for row in rows}
    if len(campaigns) != 1:
        raise ValueError("只接受同一场风雪后的测深轮次。请按轮次分别计算。")
    transects = {}
    groups = {}
    for row in rows:  # 文件顺序即到达顺序，同点归并不能先排序。
        validate_row(row)
        transect = row["transect"]
        across = row["along_fence_m"]
        if transects.setdefault(transect, across) != across:
            raise ValueError(f"样线 {transect} 的沿栅坐标不一致。")
        groups.setdefault((across, row["downwind_m"]), []).append(row)
    merged, held = [], []
    for records in groups.values():
        point, conflicts = merge_location(records)
        merged.append(point)
        held.extend(conflicts)
    by_stage = defaultdict(list)
    for row in sorted(merged, key=lambda row: (row["transect"], row["downwind_m"], row["sample_id"])):
        by_stage[row["split"]].append(row)
    training, holdout, pending = (by_stage[stage] for stage in STAGES)
    if not 20 <= len(training) <= MAX_FIT_POINTS or len(holdout) < 6 or not pending:
        raise ValueError("每轮至少需 20 个拟合点、6 个盲测点和 1 个候选点，拟合点最多 400 个。")
    training_transects = {row["transect"] for row in training}
    holdout_transects = {row["transect"] for row in holdout}
    if len(training_transects) < 3 or training_transects & holdout_transects:
        raise ValueError("至少保留三条拟合样线，盲测样线必须与拟合样线分开。")
    exact_depths = [row["depth_cm"] for row in training if row["depth_cm"] is not None]
    if len(exact_depths) < 2 or np.ptp(exact_depths) <= 5:
        raise ValueError("拟合点实测雪深变化不足 5 cm，无法建立此轮堆雪曲面。")
    return training, holdout, pending, held


def locations(rows):
    return [[row["along_fence_m"], row["downwind_m"]] for row in rows]
