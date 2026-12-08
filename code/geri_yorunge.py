"""Kinematik geri yörünge (HYSPLIT benzeri, 2B) — ERA5 0,25° ızgara rüzgârı, uzay-zamanda değişken.
Her şikayet noktasından 6 saat geriye, 5 dk adımla; rüzgâr 4x3 ERA5 noktasından iki-doğrusal (uzay) ve doğrusal (zaman) enterpole.
Boş model: gün bloklu — aynı güne ait tüm şikayetler birlikte, aynı konum ve saatte, ±30 gün içinde rastgele başka bir güne kaydırılır
(mevsim, gün içi döngü ve gün içi kümelenme korunur). Tekrar sayısı NREP ortam değişkeni (varsayılan 999).
KOORD=ham ortam değişkeni: ondalığı ölçeklenerek düzeltilmiş koordinatlar dışlanır (duyarlılık).
Çalıştırma: python -X utf8 geri_yorunge.py [10m|100m]
Çıktı: cikti/yorunge_tesis_testi_<seviye>.csv, cikti/yorunge_<seviye>.json, fig/10_yorunge_yogunluk_<seviye>.png, fig/11_ornek_gece_<seviye>.png
Kısıt: dikey hareket, türbülans ve yayılım yok; HYSPLIT/FLEXPART ile doğrulanmalı.
"""
import json, os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from tesis import tesis_testi_akis
H = os.path.dirname(os.path.abspath(__file__)); LEV = sys.argv[1] if len(sys.argv) > 1 else '10m'
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})
lat0 = 41.16; kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
rng = np.random.default_rng(3); NREP, HOURS, DT = int(os.environ.get('NREP', 999)), 6, 5 / 60
HAM = os.environ.get('KOORD') == 'ham'

# ---- ERA5 ızgarası ----
G = json.load(open(f'{H}/era5_grid.json', encoding='utf-8'))
glat, glon = np.array([41.0, 41.25, 41.5]), np.array([27.5, 27.75, 28.0, 28.25])
times = pd.to_datetime(G[0]['hourly']['time'])
U = np.zeros((len(times), 3, 4)); V = np.zeros_like(U)
for g in G:
    i, j = int(np.argmin(abs(glat - g['latitude']))), int(np.argmin(abs(glon - g['longitude'])))
    ws, wd = np.array(g['hourly'][f'wind_speed_{LEV}'], float), np.radians(np.array(g['hourly'][f'wind_direction_{LEV}'], float))
    U[:, i, j], V[:, i, j] = -ws * np.sin(wd), -ws * np.cos(wd)   # m/s, doğuya / kuzeye
U, V = np.nan_to_num(U), np.nan_to_num(V)
t_base = times[0]

def wind(th, lat, lon):
    """th: ızgara başlangıcından saat (float); iki-doğrusal uzay + doğrusal zaman."""
    fi = np.clip((lat - glat[0]) / .25, 0, 1.9999); fj = np.clip((lon - glon[0]) / .25, 0, 2.9999)
    i, j = fi.astype(int), fj.astype(int); a, b = fi - i, fj - j
    th = np.clip(th, 0, len(times) - 1.0001); k = th.astype(int); c = th - k
    def bil(A, kk):
        return ((1 - a) * (1 - b) * A[kk, i, j] + (1 - a) * b * A[kk, i, j + 1] + a * (1 - b) * A[kk, i + 1, j] + a * b * A[kk, i + 1, j + 1])
    return (1 - c) * bil(U, k) + c * bil(U, k + 1), (1 - c) * bil(V, k) + c * bil(V, k + 1)

def back(lat, lon, th):
    n = int(HOURS / DT); P = np.empty((len(lat), n + 1, 2)); P[:, 0, 0], P[:, 0, 1] = lat, lon
    la, lo, t = lat.copy(), lon.copy(), th.copy()
    for s in range(1, n + 1):   # ara nokta (RK2) yöntemi
        u1, v1 = wind(t, la, lo)
        lam, lom = la - v1 * 3.6 * DT / 2 / ky, lo - u1 * 3.6 * DT / 2 / kx
        u2, v2 = wind(t - DT / 2, lam, lom)
        la, lo, t = la - v2 * 3.6 * DT / ky, lo - u2 * 3.6 * DT / kx, t - DT
        P[:, s, 0], P[:, s, 1] = la, lo
    return P

# ---- şikayetler ----
m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)
def fix(v, lo, hi):
    v = pd.to_numeric(v, errors='coerce').astype(float).values
    for k in range(1, 8):
        w = v / 10**k; v = np.where((v > hi) & (w >= lo) & (w <= hi), w, v)
    return v
m['lat'], m['lon'] = fix(m.Latitude, 40.9, 41.4), fix(m.Longitude, 27.4, 28.2)
m['olcekli'] = (m.lat != pd.to_numeric(m.Latitude, errors='coerce')) | (m.lon != pd.to_numeric(m.Longitude, errors='coerce'))
m = m[m.lat.between(41.05, 41.30) & m.lon.between(27.60, 28.05)].reset_index(drop=True)
D = pd.read_csv(f'{H}/cikti/gunluk_seri.csv', index_col=0, parse_dates=True)
m['epizot'] = m.dt.dt.normalize().isin(D.index[D.E15])
if len(sys.argv) > 2:
    a_, b_ = sys.argv[2].split(':'); m = m[(m.dt >= a_) & (m.dt < pd.Timestamp(b_) + pd.Timedelta(days=1))].reset_index(drop=True)
N_OLCEKLI = int(m.olcekli.sum())
if HAM: m = m[~m.olcekli].reset_index(drop=True)
TAG = LEV + ('_' + sys.argv[2].replace(':', '_') if len(sys.argv) > 2 else '') + ('_ham' if HAM else '')
LAT, LON = m.lat.values, m.lon.values
th0 = ((m.dt - t_base) / pd.Timedelta(hours=1)).values
ok_t = (th0 > HOURS) & (th0 < len(times) - 1); m, LAT, LON, th0 = m[ok_t].reset_index(drop=True), LAT[ok_t], LON[ok_t], th0[ok_t]
OUT = {'seviye': LEV, 'n_sikayet': len(m), 'n_epizot': int(m.epizot.sum()), 'saat': HOURS, 'tekrar': NREP, 'bos_model': 'gun_bloklu', 'n_olcekli_koordinat_alan_icinde': N_OLCEKLI, 'olcekliler_dislandi': HAM}

obs = back(LAT, LON, th0)
gun = pd.factorize(m.dt.dt.normalize())[0]; NG = gun.max() + 1
def nuller():   # gün bloklu kaydırma: aynı günün şikayetleri aynı ofsetle
    for _ in range(NREP):
        ofs = np.where(rng.random(NG) < .5, -1, 1) * rng.integers(1, 31, NG)
        yield back(LAT, LON, th0 + 24 * ofs[gun])
OUT['ort_6sa_yol_km_gozlenen'] = round(float(np.median(np.hypot((obs[:, -1, 1] - LON) * kx, (obs[:, -1, 0] - LAT) * ky))), 2)

# ---- tesis isabet testi (tesis.py) ----
gx, gy = np.arange(27.45, 28.30, 0.01), np.arange(40.98, 41.42, 0.0075)
def dens(P): return np.histogram2d(P[:, 1:, 0].ravel(), P[:, 1:, 1].ravel(), bins=[gy, gx])[0]
T, fac, Dn = tesis_testi_akis(obs, nuller(), m.epizot.values, DT, yogunluk=dens)
np.savez_compressed(f'{H}/cikti/yorunge_obs_{TAG}.npz', obs=obs.astype(np.float32), dt=m.dt.values.astype('datetime64[m]'), epizot=m.epizot.values)
T.to_csv(f'{H}/cikti/yorunge_tesis_testi_{TAG}.csv', index=False)
OUT['tesis'] = T.to_dict('records')

# ---- yörünge yoğunluğu (residence time) haritası: gözlenen / boş ----
Do = dens(obs)
R = np.where(Dn > 20, Do / Dn, np.nan)
fig, ax = plt.subplots(figsize=(9.5, 6.3))
pc = ax.pcolormesh(gx, gy, R, cmap='RdBu_r', vmin=.6, vmax=1.4, shading='flat', alpha=.85)
col = {'sanayi': 'k', 'atiksu': 'tab:green', 'depolama': 'tab:purple'}
for k, f in fac.items():
    for xy in f['xy']: ax.fill(xy[:, 0], xy[:, 1], fc='none', ec=col[f['tur']], lw=.5 if f['tur'] == 'sanayi' else 1)
for _, r in T[(T.q < .05) & T.ad.str.contains('Organize|Endüstri Bölgesi|Çöplü|çöplü')].iterrows():
    V_ = np.vstack(fac[r.ad]['xy'])
    ax.annotate(f"{r.ad.replace('Organize Sanayi Bölgesi', 'OSB')} ({r.oran:.2f})", (V_[:, 0].mean(), V_[:, 1].mean()), fontsize=6.5,
                xytext=(4, 3), textcoords='offset points', bbox=dict(fc='w', ec='none', alpha=.75, pad=.4))
ax.scatter(LON, LAT, s=.5, c='k', alpha=.1); ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.set_xlim(gx[0], gx[-1]); ax.set_ylim(gy[0], gy[-1])
fig.colorbar(pc, ax=ax, shrink=.8, label='Yörünge kalış süresi: gözlenen / boş model')
ax.set_title(f'6 saatlik geri yörüngeler (ERA5 {LEV} rüzgârı), gün bloklu boş model ({NREP} tekrar)\n(etiket: tesis isabet oranı, q<0,05)')
fig.text(.01, .01, 'Poligonlar: © OpenStreetMap katkıcıları (ODbL). Kinematik 2B yörünge; dikey hareket ve yayılım yok.', fontsize=6)
fig.tight_layout(); fig.savefig(f'{H}/fig/10_yorunge_yogunluk_{TAG}.png'); plt.close()

# ---- örnek: en yoğun epizot gecesi ----
top_day = D.n.idxmax(); sel_i = np.where((m.dt >= top_day - pd.Timedelta(hours=6)) & (m.dt < top_day + pd.Timedelta(hours=30)))[0]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for k, f in fac.items():
    for xy in f['xy']: ax.fill(xy[:, 0], xy[:, 1], fc='0.85' if f['tur'] == 'sanayi' else 'none', ec=col[f['tur']], lw=.4)
for i in sel_i: ax.plot(obs[i, :, 1], obs[i, :, 0], '-', c=plt.cm.viridis(m.dt.iloc[i].hour / 23), lw=.6, alpha=.7)
ax.scatter(LON[sel_i], LAT[sel_i], s=6, c='r', zorder=3, label='şikayet')
ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.set_xlim(27.55, 28.20); ax.set_ylim(41.02, 41.38)
sm_ = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(0, 23)); fig.colorbar(sm_, ax=ax, shrink=.7, label='Şikayet saati')
ax.set_title(f'{top_day.date()} epizodu: {len(sel_i)} şikayetin 6 saatlik geri yörüngeleri ({LEV})'); ax.legend(loc='lower left', frameon=False)
fig.text(.01, .01, '© OpenStreetMap katkıcıları (ODbL)', fontsize=6); fig.tight_layout(); fig.savefig(f'{H}/fig/11_ornek_gece_{TAG}.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/yorunge_{TAG}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 50)
print({k: v for k, v in OUT.items() if k != 'tesis'}); print(T.to_string(index=False))
