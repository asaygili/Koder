"""Uzak kaynak testi: 25 km rüzgâr-üstü ışınlar + tesis bazlı isabet testi.
Girdi : veri/User ID Masking Data.xlsx, era5_corlu.json, veri/osm_sanayi.json, cikti/gunluk_seri.csv (analiz.py)
Çıktı : fig/8_uzun_isin_OSB.png, cikti/tesis_isabet_testi.csv, cikti/uzak_osb.json
Varsayım: rüzgâr yönü tüm alan için tek ERA5 noktasından ve düz çizgi taşınım — 25 km'de kaba bir yaklaşım.
"""
import json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})
lat0 = 41.16; kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
rng = np.random.default_rng(11)

# ---- şikayet + rüzgâr (analiz.py ile aynı temizlik) ----
m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)
def fix(v, lo, hi):
    v = pd.to_numeric(v, errors='coerce').astype(float).values
    for k in range(1, 8):
        w = v / 10**k; v = np.where((v > hi) & (w >= lo) & (w <= hi), w, v)
    return v
m['lat'], m['lon'] = fix(m.Latitude, 40.9, 41.4), fix(m.Longitude, 27.4, 28.2)
m = m[m.lat.between(41.05, 41.30) & m.lon.between(27.60, 28.05)]
e = json.load(open(f'{H}/era5_corlu.json', encoding='utf-8'))['hourly']
w = pd.DataFrame({'t': pd.to_datetime(e['time']), 'WS': e['wind_speed_10m'], 'WD': e['wind_direction_10m']}).set_index('t')
u, v = -w.WS * np.sin(np.radians(w.WD)), -w.WS * np.cos(np.radians(w.WD))
w['WS3'] = w.WS.rolling(3, 1).mean()
w['WD3'] = (np.degrees(np.arctan2(-u.rolling(3, 1).mean(), -v.rolling(3, 1).mean())) + 360) % 360
m = m.join(w[['WS3', 'WD3']], on=m.dt.dt.floor('h')).dropna(subset=['WD3'])
m = m[m.WS3 >= 1.0].reset_index(drop=True)
D = pd.read_csv(f'{H}/cikti/gunluk_seri.csv', index_col=0, parse_dates=True)
m['epizot'] = m.dt.dt.normalize().isin(D.index[D.E15])
LAT, LON, WD = m.lat.values, m.lon.values, m.WD3.values
OUT = {'n_sikayet': len(m), 'n_epizot_gunu_sikayeti': int(m.epizot.sum())}

# ---- OSM tesisleri: ada göre birleştir ----
els = json.load(open(f'{H}/veri/osm_sanayi.json', encoding='utf-8'))['elements']
fac = {}
for el in els:
    t = el.get('tags', {}); ad = t.get('name')
    tur = 'atiksu' if t.get('man_made') == 'wastewater_plant' else 'depolama' if t.get('landuse') == 'landfill' else 'sanayi'
    rings = [el['geometry']] if el['type'] == 'way' else [mb['geometry'] for mb in el.get('members', []) if mb.get('role') == 'outer' and 'geometry' in mb]
    for r in rings:
        xy = np.array([(p['lon'], p['lat']) for p in r])
        if len(xy) < 3: continue
        A = 0.5 * abs(np.dot((xy[:, 0] - xy[:, 0].mean()) * kx, np.roll((xy[:, 1] - xy[:, 1].mean()) * ky, 1)) -
                      np.dot((xy[:, 1] - xy[:, 1].mean()) * ky, np.roll((xy[:, 0] - xy[:, 0].mean()) * kx, 1)))
        key = ad or f'adsız_{tur}_{len(fac)}'
        fac.setdefault(key, {'tur': tur, 'xy': [], 'alan': 0.0, 'adli': bool(ad)})
        fac[key]['xy'].append(xy); fac[key]['alan'] += A
polys_all = [(k, f['tur'], x) for k, f in fac.items() for x in f['xy']]
# test edilecekler: OSB/serbest bölge/OSB arıtma/çöplük + büyük (>0,3 km²) adlı alanlar
sel = {k: f for k, f in fac.items() if f['adli'] and (any(s in k for s in ['Organize', 'OSB', 'Endüstri Bölgesi', 'Serbest Bölge', 'çöplü', 'Çöplü', 'Arıtma'])
                                                       or f['alan'] > 0.3)}

# ---- Test: tesisin açısal kapsamı içine düşen rüzgâr-üstü yön oranı, yön permütasyonuna karşı ----
TOL, RMAX, NP = 10.0, 30.0, 999   # ±10° rüzgâr belirsizliği, 30 km menzil
def wrap(a): return (a + 180) % 360 - 180
P = np.array([rng.permutation(len(WD)) for _ in range(NP)])
rows = []
for k, f in sel.items():
    V = np.vstack(f['xy'])
    dx, dy = (V[None, :, 0] - LON[:, None]) * kx, (V[None, :, 1] - LAT[:, None]) * ky
    brg = np.degrees(np.arctan2(dx, dy)); dist = np.hypot(dx, dy)
    cx, cy = (V[:, 0].mean() - LON) * kx, (V[:, 1].mean() - LAT) * ky
    bc = np.degrees(np.arctan2(cx, cy)); rel = wrap(brg - bc[:, None])
    lo, hi = rel.min(1) - TOL, rel.max(1) + TOL
    inside = (dist.min(1) < 0.3)                     # şikayet tesisin içinde/yanında: yönden bağımsız, dışla
    ok = (dist.min(1) <= RMAX) & ~inside
    def hits(wd):
        r = wrap(wd - bc); return ((r >= lo) & (r <= hi) & ok)
    obs_all = hits(WD)
    null = np.array([hits(WD[p]).mean() for p in P])
    ratio = obs_all.mean() / null.mean()
    pval = (np.sum(null >= obs_all.mean()) + 1) / (NP + 1)
    rows.append({'ad': k, 'tur': f['tur'], 'alan_km2': round(f['alan'], 2),
                 'merkeze_uzaklik_km': round(float(np.hypot((V[:, 0].mean() - 27.822) * kx, (V[:, 1].mean() - 41.155) * ky)), 1),
                 'yon_merkezden': ['K', 'KKD', 'KD', 'DKD', 'D', 'DGD', 'GD', 'GGD', 'G', 'GGB', 'GB', 'BGB', 'B', 'BKB', 'KB', 'KKB'][
                     int(((np.degrees(np.arctan2((V[:, 0].mean() - 27.822) * kx, (V[:, 1].mean() - 41.155) * ky)) + 371.25) % 360) // 22.5)],
                 'isabet_gozlenen': round(float(obs_all.mean()), 4), 'isabet_beklenen': round(float(null.mean()), 4),
                 'oran': round(float(ratio), 3), 'p_perm': round(float(pval), 4)})
T = pd.DataFrame(rows).sort_values('oran', ascending=False)

# epizot günleri: aynı test yalnız epizot şikayetlerinde (permütasyon da kendi içinde)
ep = m.epizot.values; WDe = WD[ep]; Pe = np.array([rng.permutation(ep.sum()) for _ in range(NP)])
er = []
for k, f in sel.items():
    V = np.vstack(f['xy']); la, lo_ = LAT[ep], LON[ep]
    dx, dy = (V[None, :, 0] - lo_[:, None]) * kx, (V[None, :, 1] - la[:, None]) * ky
    brg = np.degrees(np.arctan2(dx, dy)); dist = np.hypot(dx, dy)
    bc = np.degrees(np.arctan2((V[:, 0].mean() - lo_) * kx, (V[:, 1].mean() - la) * ky)); rel = wrap(brg - bc[:, None])
    lo, hi = rel.min(1) - TOL, rel.max(1) + TOL; ok = (dist.min(1) <= RMAX) & (dist.min(1) >= 0.3)
    hit = lambda wd: ((wrap(wd - bc) >= lo) & (wrap(wd - bc) <= hi) & ok).mean()
    o = hit(WDe); nl = np.array([hit(WDe[p]) for p in Pe])
    er.append({'ad': k, 'oran_epizot': round(float(o / nl.mean()), 3), 'p_epizot': round(float((np.sum(nl >= o) + 1) / (NP + 1)), 4)})
T = T.merge(pd.DataFrame(er), on='ad')
# çoklu karşılaştırma: Benjamini–Hochberg
def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out
T['q_BH'] = bh(T.p_perm).round(4); T['q_BH_epizot'] = bh(T.p_epizot).round(4)
T = T.sort_values('oran', ascending=False); T.to_csv(f'{H}/cikti/tesis_isabet_testi.csv', index=False)
OUT['tesis_testi'] = T.to_dict('records')

# ---- Geniş alan haritası: 25 km ışın, ~1 km hücre, permütasyon normalizasyonu ----
gx = np.arange(27.45, 28.25, 0.012); gy = np.arange(40.98, 41.38, 0.009)
def dens(wd, L=25.0, step=0.5):
    s = np.arange(step, L + 1e-9, step)
    X = LON[:, None] + np.sin(np.radians(wd))[:, None] * s / kx
    Y = LAT[:, None] + np.cos(np.radians(wd))[:, None] * s / ky
    return np.histogram2d(Y.ravel(), X.ravel(), bins=[gy, gx])[0]
obs = dens(WD); null = sum(dens(WD[rng.permutation(len(WD))]) for _ in range(100)) / 100
R = np.where(null > 15, obs / null, np.nan)
fig, ax = plt.subplots(figsize=(9.5, 6.3))
pc = ax.pcolormesh(gx, gy, R, cmap='RdBu_r', vmin=.5, vmax=1.5, shading='flat', alpha=.85)
col = {'sanayi': 'k', 'atiksu': 'tab:green', 'depolama': 'tab:purple'}
for k, t, xy in polys_all: ax.fill(xy[:, 0], xy[:, 1], fc='none', ec=col[t], lw=.5 if t == 'sanayi' else 1)
for _, r in T[(T.p_perm < 0.05) & T.ad.str.contains('Organize|Endüstri Bölgesi')].iterrows():
    V = np.vstack(fac[r.ad]['xy']); x, y = V[:, 0].mean(), V[:, 1].mean()
    if gx[0] < x < gx[-1] and gy[0] < y < gy[-1]:
        ax.annotate(f"{r.ad.replace('Organize Sanayi Bölgesi', 'OSB')} ({r.oran:.2f})", (x, y), fontsize=6.5, xytext=(4, 3), textcoords='offset points',
                    bbox=dict(fc='w', ec='none', alpha=.75, pad=.4))
ax.scatter(LON, LAT, s=.5, c='k', alpha=.1)
ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.set_xlim(gx[0], gx[-1]); ax.set_ylim(gy[0], gy[-1])
fig.colorbar(pc, ax=ax, shrink=.8, label='Gözlenen / beklenen ışın yoğunluğu (25 km)')
ax.set_title('Uzun ışın (25 km) rüzgâr-üstü geri izleme ve sanayi alanları\n(etiket: OSB isabet oranı, permütasyon p<0,05; tüm tesisler: cikti/tesis_isabet_testi.csv)')
fig.text(.01, .01, 'Poligonlar: © OpenStreetMap katkıcıları (ODbL). Tek nokta ERA5 rüzgârı, düz çizgi taşınım varsayımı.', fontsize=6)
fig.tight_layout(); fig.savefig(f'{H}/fig/8_uzun_isin_OSB.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/uzak_osb.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 45)
print(OUT['n_sikayet'], OUT['n_epizot_gunu_sikayeti']); print(T.to_string(index=False))
