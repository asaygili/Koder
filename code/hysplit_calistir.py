"""HYSPLIT (hyts_std) geri yörüngeleri — GDAS1 1°, Ağustos–Eylül 2021 şikayetleri.
Gerekli: HYSPLIT kurulu (varsayılan C:\\hysplit; başka yerse HYSPLIT_DIR ortam değişkeni), hysplit/met/gdas1.{aug,sep}21.w1..w5
Çalıştırma: python -X utf8 hysplit_calistir.py [NREP=19] [YUKSEKLIK_m=50]
Boş model: geri_yorunge.py ile aynı, gün bloklu — aynı günün şikayetleri birlikte, aynı konum ve saatte ±30 gün içinde başka bir güne (veri penceresinde kalacak şekilde).
Çıktı: cikti/hysplit_tesis_testi.csv, cikti/hysplit_vs_era5.csv, cikti/hysplit.json, fig/12_hysplit_ornek_gece.png
"""
import json, os, sys, shutil, subprocess, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from tesis import tesis_testi, kx, ky, lat0
H = os.path.dirname(os.path.abspath(__file__))
HY = os.environ.get('HYSPLIT_DIR', r'C:\hysplit'); EXE = os.path.join(HY, 'exec', 'hyts_std.exe')
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 19; ZAGL = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
HOURS, TOUT = 6, 10                    # 6 saat geri, 10 dk çıktı
MET = os.path.join(H, 'hysplit', 'met'); WORK = os.environ.get('HYSPLIT_WORK', os.path.join(HY, 'calisma'))   # E: kotası dolu: çalışma klasörü HYSPLIT yanında
METF = [f'gdas1.{mo}21.w{w}' for mo in ('aug', 'sep') for w in range(1, 6)]
W0, W1 = pd.Timestamp('2021-08-01 06:00'), pd.Timestamp('2021-09-30 23:00')   # UTC; yörünge için 6 sa pay
assert os.path.exists(EXE), f'HYSPLIT bulunamadı: {EXE} — HYSPLIT_DIR ayarlayın.'
miss = [f for f in METF if not os.path.exists(os.path.join(MET, f))]; assert not miss, f'Eksik meteoroloji: {miss}'
rng = np.random.default_rng(5)

# ---- şikayetler (analiz.py ile aynı temizlik) ----
m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)
def fix(v, lo, hi):
    v = pd.to_numeric(v, errors='coerce').astype(float).values
    for k in range(1, 8):
        w = v / 10**k; v = np.where((v > hi) & (w >= lo) & (w <= hi), w, v)
    return v
m['lat'], m['lon'] = fix(m.Latitude, 40.9, 41.4), fix(m.Longitude, 27.4, 28.2)
m = m[m.lat.between(41.05, 41.30) & m.lon.between(27.60, 28.05)]
m['utc'] = (m.dt - pd.Timedelta(hours=3)).dt.floor('h')        # Türkiye UTC+3; HYSPLIT tam saatten başlatılır
m = m[(m.utc >= W0) & (m.utc <= W1)].reset_index(drop=True)
D = pd.read_csv(f'{H}/cikti/gunluk_seri.csv', index_col=0, parse_dates=True)
m['epizot'] = m.dt.dt.normalize().isin(D.index[D.E15])
print(f'{len(m)} şikayet, {m.utc.nunique()} farklı başlangıç saati, NREP={NREP}, yükseklik={ZAGL} m')

def control(t, pts, d):
    lines = [t.strftime('%y %m %d %H'), str(len(pts))] + [f'{a:.4f} {b:.4f} {ZAGL:.1f}' for a, b in pts]
    lines += [str(-HOURS), '0', '10000.0', str(len(METF))]
    for f in METF: lines += [MET + os.sep, f]
    lines += [d + os.sep, 'tdump']
    open(os.path.join(d, 'CONTROL'), 'w').write('\n'.join(lines) + '\n')

def parse_tdump(fn, n):
    L = open(fn).read().splitlines(); i = 1 + int(L[0].split()[0])       # meteoroloji ızgara satırları
    ntr = int(L[i].split()[0]); i += 1 + ntr; i += 1                      # başlangıç satırları + tanı değişkeni satırı
    steps = HOURS * 60 // TOUT + 1; P = np.full((n, steps, 2), np.nan)
    for ln in L[i:]:
        s = ln.split()
        if len(s) < 12: continue
        k, age = int(s[0]) - 1, float(s[8]); j = int(round(abs(age) * 60 / TOUT))
        if 0 <= j < steps: P[k, j] = float(s[9]), float(s[10])
    for j in range(1, steps):                                             # erken biten yörüngeyi son noktayla doldur
        bad = np.isnan(P[:, j, 0]); P[bad, j] = P[bad, j - 1]
    return P

def run_group(args):
    t, idx, wid = args
    d = os.path.join(WORK, f'w{wid}'); os.makedirs(d, exist_ok=True)
    for f in ('ASCDATA.CFG',):
        if not os.path.exists(os.path.join(d, f)): shutil.copy(os.path.join(HY, 'bdyfiles', f), d)
    open(os.path.join(d, 'SETUP.CFG'), 'w').write(f'&SETUP\n tout={TOUT},\n kmsl=0,\n/\n')
    tf = os.path.join(d, 'tdump')
    if os.path.exists(tf): os.remove(tf)
    control(t, list(zip(m.lat.values[idx], m.lon.values[idx])), d)
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    if not os.path.exists(tf): raise RuntimeError(f'{t}: HYSPLIT çıktı üretmedi\n{r.stdout[-800:]}\n{r.stderr[-800:]}')
    return idx, parse_tdump(tf, len(idx))

def trajectories(starts):
    """starts: her şikayet için UTC başlangıç saati; aynı saattekiler tek HYSPLIT koşusunda gruplanır."""
    out = np.full((len(m), HOURS * 60 // TOUT + 1, 2), np.nan)
    groups = pd.Series(range(len(m))).groupby(starts).apply(list)
    nw = max(1, (os.cpu_count() or 2) - 1)
    jobs = [(t, np.array(ix), i % nw) for i, (t, ix) in enumerate(groups.items())]
    # aynı çalışma klasörünü iki iş aynı anda kullanmasın: işçi başına sıralı kuyruk
    by_w = [[j for j in jobs if j[2] == w] for w in range(nw)]
    with ThreadPoolExecutor(nw) as ex:
        for res in ex.map(lambda q: [run_group(j) for j in q], by_w):
            for idx, P in res: out[idx] = P
    return out

GUN = m.dt.dt.normalize()
def shifted():   # gün bloklu: aynı günün tüm şikayetleri aynı ofsetle kaydırılır (veri penceresinde kalacak şekilde)
    s = m.utc.copy()
    for g, idx in m.groupby(GUN).groups.items():
        u = m.utc.loc[idx]
        while True:
            o = pd.Timedelta(days=int(rng.choice([-1, 1]) * rng.integers(1, 31)))
            if (u + o).min() >= W0 and (u + o).max() <= W1: s.loc[idx] = u + o; break
    return pd.DatetimeIndex(s.values)

import time; t0 = time.time()
obs = trajectories(m.utc); print(f'gözlenen yörüngeler: {time.time() - t0:.0f} sn')
nulls = []
for r in range(NREP):
    nulls.append(trajectories(shifted())); print(f'boş model {r + 1}/{NREP}: {time.time() - t0:.0f} sn', flush=True)
np.savez_compressed(os.path.join(HY, 'yorungeler.npz'), obs=obs, nulls=np.array(nulls))

T, fac = tesis_testi(obs, nulls, m.epizot.values, TOUT / 60)
T.to_csv(f'{H}/cikti/hysplit_tesis_testi.csv', index=False)
OUT = {'n_sikayet': len(m), 'n_baslangic_saati': int(m.utc.nunique()), 'NREP': NREP, 'yukseklik_m_agl': ZAGL,
       'medyan_6sa_yol_km': round(float(np.nanmedian(np.hypot((obs[:, -1, 1] - obs[:, 0, 1]) * kx, (obs[:, -1, 0] - obs[:, 0, 0]) * ky))), 1),
       'tesis': T.to_dict('records')}

# ERA5 kinematik yörüngelerle aynı dönemde karşılaştırma (geri_yorunge.py 10m 2021-08-01:2021-09-30 çalışmış olmalı)
ef = f'{H}/cikti/yorunge_tesis_testi_10m_2021-08-01_2021-09-30.csv'
if os.path.exists(ef):
    E = pd.read_csv(ef)[['ad', 'oran', 'q', 'oran_epizot']].rename(columns=lambda c: c if c == 'ad' else c + '_ERA5')
    C = T[['ad', 'uzaklik_km', 'oran', 'q', 'oran_epizot', 'medyan_varis_saat']].merge(E, on='ad')
    C.to_csv(f'{H}/cikti/hysplit_vs_era5.csv', index=False)
    OUT['spearman_oran_HYSPLIT_ERA5'] = round(float(C[['oran', 'oran_ERA5']].corr('spearman').iloc[0, 1]), 3)

# örnek: en yoğun epizot günü
top = D.n.idxmax(); sel = np.where(m.dt.dt.normalize() == top)[0]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
col = {'sanayi': 'k', 'atiksu': 'tab:green', 'depolama': 'tab:purple'}
for f in fac.values():
    for xy in f['xy']: ax.fill(xy[:, 0], xy[:, 1], fc='0.85' if f['tur'] == 'sanayi' else 'none', ec=col[f['tur']], lw=.4)
for i in sel: ax.plot(obs[i, :, 1], obs[i, :, 0], '-', c=plt.cm.viridis(m.dt.iloc[i].hour / 23), lw=.6, alpha=.7)
ax.scatter(m.lon.values[sel], m.lat.values[sel], s=6, c='r', zorder=3, label='şikayet')
ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.set_xlim(27.55, 28.20); ax.set_ylim(41.02, 41.38); ax.legend(loc='lower left', frameon=False)
fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(0, 23)), ax=ax, shrink=.7, label='Şikayet saati')
ax.set_title(f'{top.date()}: {len(sel)} şikayetin HYSPLIT geri yörüngeleri (GDAS1, {ZAGL:.0f} m)')
fig.text(.01, .01, '© OpenStreetMap katkıcıları (ODbL). NOAA ARL HYSPLIT, GDAS1 1°.', fontsize=6)
fig.tight_layout(); fig.savefig(f'{H}/fig/12_hysplit_ornek_gece.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/hysplit.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 45)
print({k: v for k, v in OUT.items() if k != 'tesis'}); print(T.to_string(index=False))
