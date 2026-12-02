from .priorities import CONFIRMED_DRIFT, ROUTINE, prioritize
from .surface import audit_surface, fit_surface, predict_intervals
from .survey import map_points


def analyze(rows, parameter):
    training, holdout, candidates, held = map_points(rows)
    model = fit_surface(training)
    mae, median_mae, coverage, bound_checks = audit_surface(model, holdout, training)
    # The untouched transects above measure generalization before reusing all observations.
    surface = fit_surface(training + holdout)
    output = [
        prioritize(row, interval, parameter)
        for row, interval in zip(candidates, predict_intervals(surface, candidates))
    ]
    prioritized = sum(point["decision"] != ROUTINE for point in output)
    reused = training + holdout
    measured = sum(row["depth_cm"] is not None for row in reused)
    summary = f"{len(output)} 个网格候选中 {prioritized} 个需要走廊核验或补测。"
    if held:
        summary += f"另有 {len(held)} 条同点冲突记录留查。"
    return {
        "summary": summary,
        "rows": output,
        "held": held,
        "metrics": [
            {"label": "独立样线盲测 MAE（cm）", "value": round(mae, 4)},
            {"label": "中位数基线 MAE（cm）", "value": round(median_mae, 4)},
            {"label": "独立样线 95% 区间覆盖率", "value": round(coverage, 4)},
            {"label": "拟合与盲测通过后汇入的实测点", "value": measured},
            {"label": "参与拟合的雪深下限点", "value": len(reused) - measured},
            {"label": "通过上界核验的盲测下限点", "value": bound_checks},
            {"label": "深雪下界达到阈值的候选点", "value": sum(point["decision"] == CONFIRMED_DRIFT for point in output)},
            {"label": "同点冲突留查记录", "value": len(held)},
        ],
        "notes": [
            "先划出整条盲测样线，以其余读数拟合固定各向异性核并评价误差与区间覆盖，过门槛后以全体读数重建此轮雪深图。",
            "量到底的盲测点照常评价误差，够不到底的只核验预测上界不低于已记雪深下限。",
            "雪深下限参与拟合但不当成实测雪深：按下限保守代入并放大噪声，不汇入实测点统计。",
            "同点迟到的实测记录须达到此前最大下限才采信，冲突记录单独留查，不回写读数。",
            "输出 95% 模型区间包括拟设测量噪声，雪深显示截断至零。阈值跨越与宽区间优先做实测补充。",
            "计算单接单时锁定读数版本，重试不更换版本；结果记录所采用的数据版本。",
            "同轮模拟导雪栅数据用于演示。现场走线只消费已签的排程样点。",
        ],
    }
