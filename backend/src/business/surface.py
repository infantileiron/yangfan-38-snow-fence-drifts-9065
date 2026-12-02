import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .survey import locations

EXACT_ALPHA = 1e-8
# 下限不是实测雪深：真实深度不低于下限，按下限保守代入，并放大噪声作软约束。
FLOOR_ALPHA = 0.05


def working_depth(row):
    return row["depth_cm"] if row["depth_cm"] is not None else row["depth_floor_cm"]


def fit_surface(rows):
    # Meter-scale covariance is different across stake lines and behind the fence.
    kernel = ConstantKernel(1.0, "fixed") * Matern(
        length_scale=[19.0, 11.0], length_scale_bounds="fixed", nu=1.5,
    ) + WhiteKernel(noise_level=0.008, noise_level_bounds="fixed")
    alpha = np.asarray([EXACT_ALPHA if row["depth_cm"] is not None else FLOOR_ALPHA for row in rows])
    return GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, optimizer=None, alpha=alpha,
    ).fit(locations(rows), [working_depth(row) for row in rows])


def predict_intervals(model, rows):
    means, deviation = model.predict(locations(rows), return_std=True)
    return zip(np.maximum(0, means), np.maximum(0, means - 1.96 * deviation),
               np.maximum(0, means + 1.96 * deviation))


def audit_surface(model, holdout, training):
    exact = [row for row in holdout if row["depth_cm"] is not None]
    bounds = [row for row in holdout if row["depth_cm"] is None]
    if not exact:
        raise ValueError("盲测样线缺少量到底的实测点，无法评价预测误差。")
    observations = np.asarray([row["depth_cm"] for row in exact])
    intervals = np.asarray(list(predict_intervals(model, exact)))
    mean_error = float(np.mean(np.abs(observations - intervals[:, 0])))
    cover = float(np.mean((intervals[:, 1] <= observations) & (observations <= intervals[:, 2])))
    baseline_depths = [row["depth_cm"] for row in training if row["depth_cm"] is not None]
    baseline = float(np.mean(np.abs(observations - np.median(baseline_depths))))
    # 够不到底的盲测点只查预测上界是否低于已记下限。
    uppers = list(predict_intervals(model, bounds)) if bounds else []
    violations = [
        row["sample_id"]
        for row, (_, _, upper) in zip(bounds, uppers)
        if upper < row["depth_floor_cm"]
    ]
    if violations:
        raise ValueError(f"盲测点 {', '.join(violations)} 的预测上界低于已记雪深下限。请检查读数。")
    if baseline <= 1e-6 or mean_error > baseline * 0.90 or cover < 0.5:
        raise ValueError("按整样线盲测时，雪深曲面或区间覆盖未达门槛。请增加实测点。")
    return mean_error, baseline, cover, len(bounds)
