"""ERA5 10 m kinematik geri yörünge (geri_yorunge.py ile aynı şema): times, wind(), back()."""
import json, os, numpy as np, pandas as pd
from tesis import kx, ky
H = os.path.dirname(os.path.abspath(__file__))
G = json.load(open(f'{H}/era5_grid.json', encoding='utf-8'))
glat, glon = np.array([41.0, 41.25, 41.5]), np.array([27.5, 27.75, 28.0, 28.25])
times = pd.to_datetime(G[0]['hourly']['time']); U = np.zeros((len(times), 3, 4)); V = np.zeros_like(U)
for g in G:
    i, j = int(np.argmin(abs(glat - g['latitude']))), int(np.argmin(abs(glon - g['longitude'])))
    ws, wd = np.array(g['hourly']['wind_speed_10m'], float), np.radians(np.array(g['hourly']['wind_direction_10m'], float))
    U[:, i, j], V[:, i, j] = -ws * np.sin(wd), -ws * np.cos(wd)
U, V = np.nan_to_num(U), np.nan_to_num(V)
def wind(th, lat, lon):
    fi = np.clip((lat - glat[0]) / .25, 0, 1.9999); fj = np.clip((lon - glon[0]) / .25, 0, 2.9999)
    i, j = fi.astype(int), fj.astype(int); a, b = fi - i, fj - j
    th = np.clip(th, 0, len(times) - 1.0001); k = th.astype(int); c = th - k
    bil = lambda X, kk: (1 - a) * (1 - b) * X[kk, i, j] + (1 - a) * b * X[kk, i, j + 1] + a * (1 - b) * X[kk, i + 1, j] + a * b * X[kk, i + 1, j + 1]
    return (1 - c) * bil(U, k) + c * bil(U, k + 1), (1 - c) * bil(V, k) + c * bil(V, k + 1)
def back(lat, lon, th, hours=6, dt=5 / 60):
    n = int(hours / dt); P = np.empty((len(lat), n + 1, 2)); P[:, 0, 0], P[:, 0, 1] = lat, lon; la, lo, t = lat.copy(), lon.copy(), th.copy()
    for s in range(1, n + 1):
        u1, v1 = wind(t, la, lo); lam, lom = la - v1 * 3.6 * dt / 2 / ky, lo - u1 * 3.6 * dt / 2 / kx
        u2, v2 = wind(t - dt / 2, lam, lom); la, lo, t = la - v2 * 3.6 * dt / ky, lo - u2 * 3.6 * dt / kx, t - dt
        P[:, s, 0], P[:, s, 1] = la, lo
    return P

