# utils/augmentations.py
import numpy as np

def simulate_fog(points, severity=0.5):
    # Drop a fraction of points (toy)
    mask = np.random.rand(points.shape[0]) > severity * 0.5
    return points[mask]

def simulate_rain(points, severity=0.3):
    n = int(points.shape[0] * severity * 0.1)
    noise = np.random.normal(0, 0.5, (n, 3))
    if n > 0:
        extra = np.concatenate([points[:n, :3] + noise, np.random.rand(n, 1)], axis=1)
        points = np.vstack([points, extra])
    return points

def apply_weather_augmentations(points, aug_cfg):
    if np.random.rand() < aug_cfg.get("fog_prob", 0.2):
        points = simulate_fog(points, severity=0.6)
    if np.random.rand() < aug_cfg.get("rain_prob", 0.2):
        points = simulate_rain(points, severity=0.4)
    return points
