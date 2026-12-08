"""Kaynak bölgesi haritası + OpenStreetMap sanayi/atıksu/depolama alanları.
Önce analiz.py çalışmış olmalı (cikti/kaynak_isin_grid.csv, cikti/CPF_yon.csv).
Girdi: veri/osm_sanayi.json (Overpass: landuse=industrial, industrial=*, wastewater_plant, landfill)
Çıktı: fig/7_kaynak_OSB.png, cikti/tesis_yon_tablosu.csv, cikti/osb_test.json
"""
import json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

# ---- OSM poligonları ----
els = json.load(open(f'{H}/veri/osm_sanayi.json', encoding='utf-8'))['elements']
polys = []
for e in els:
    t = e.get('tags', {})
    kind = 'atiksu' if t.get('man_made') == 'wastewater_plant' else 'depolama' if t.get('landuse') == 'landfill' else 'sanayi'
    rings = [e['geometry']] if e['type'] == 'way' else [mb['geometry'] for mb in e.get('members', []) if mb.get('role') == 'outer' and 'geometry' in mb]
    for r in rings:
        xy = np.array([(p['lon'], p['lat']) for p in r])
        if len(xy) >= 3: polys.append({'ad': t.get('name'), 'tur': kind, 'xy': xy})
print('poligon', len(polys), pd.Series([p['tur'] for p in polys]).value_counts().to_dict())

# ---- grid ve tesis maskesi ----
g = pd.read_csv(f'{H}/cikti/kaynak_isin_grid.csv')
g = g[g.beklenen > 20].reset_index(drop=True)         # yeterli ışın geçen hücreler
pts = g[['lon', 'lat']].values
lat0 = 41.16; kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
def inside(poly, buf_km=0.0):
    if buf_km == 0: return Path(poly).contains_points(pts)
    # tampon: hücre merkezi poligon köşelerinden birine buf_km'den yakınsa ya da içindeyse
    d = np.hypot((pts[:, None, 0] - poly[None, :, 0]) * kx, (pts[:, None, 1] - poly[None, :, 1]) * ky).min(1)
    return Path(poly).contains_points(pts) | (d <= buf_km)
g['sanayi'] = np.zeros(len(g), bool)
for p in polys:
    if p['tur'] == 'sanayi': g['sanayi'] |= inside(p['xy'], 0.2)   # ~hücre yarı boyu tampon
OUT = {'hucre_n': len(g), 'sanayi_hucre_n': int(g.sanayi.sum())}

# ---- Test 1: sanayi hücrelerinde oran daha mı yüksek? ----
a, b = g.oran[g.sanayi], g.oran[~g.sanayi]
OUT['oran_medyan_sanayi'], OUT['oran_medyan_diger'] = round(a.median(), 3), round(b.median(), 3)
OUT['MannWhitney_p'] = float(f'{stats.mannwhitneyu(a, b, alternative="greater").pvalue:.2g}')
# Test 2: mekânsal öz-ilişkiye dayanıklı — sanayi maskesini rastgele kaydırıp ortalama oranın dağılımı
I = np.round((g.lat - g.lat.min()) / 0.003).astype(int).values; J = np.round((g.lon - g.lon.min()) / 0.004).astype(int).values
R = np.full((I.max() + 1, J.max() + 1), np.nan); R[I, J] = g.oran.values
M = np.zeros_like(R, bool); M[I, J] = g.sanayi.values
obs = np.nanmean(R[M]); rng = np.random.default_rng(7); null = []
while len(null) < 999:
    di, dj = rng.integers(-R.shape[0] // 2, R.shape[0] // 2), rng.integers(-R.shape[1] // 2, R.shape[1] // 2)
    if abs(di) < 3 and abs(dj) < 3: continue
    Ms = np.roll(np.roll(M, di, 0), dj, 1); v = R[Ms & ~np.isnan(R)]
    if len(v) >= 0.5 * M.sum(): null.append(v.mean())
OUT['ortalama_oran_sanayi'] = round(float(obs), 3); OUT['kaydirma_null_ort'] = round(float(np.mean(null)), 3)
OUT['kaydirma_p'] = round(float((np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)), 4)

# ---- Test 3: adlandırılmış/büyük tesisler — yön ve CPF ----
cpf = pd.read_csv(f'{H}/cikti/CPF_yon.csv', index_col=0)['mean']
names16 = ['K', 'KKD', 'KD', 'DKD', 'D', 'DGD', 'GD', 'GGD', 'G', 'GGB', 'GB', 'BGB', 'B', 'BKB', 'KB', 'KKB']
c_lat, c_lon = 41.155, 27.822   # şikayet medyan merkezi (analiz.py çıktısıyla uyumlu)
def area_km2(xy):
    x, y = (xy[:, 0] - xy[:, 0].mean()) * kx, (xy[:, 1] - xy[:, 1].mean()) * ky
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
rows = []
for p in polys:
    A = area_km2(p['xy'])
    if not (p['ad'] or A > 0.15 or p['tur'] != 'sanayi'): continue
    lon, lat = p['xy'][:, 0].mean(), p['xy'][:, 1].mean()
    dx, dy = (lon - c_lon) * kx, (lat - c_lat) * ky
    brg = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    sec = names16[int(((brg + 11.25) % 360) // 22.5)]
    m = inside(p['xy'], 0.3)
    rows.append({'ad': p['ad'] or f"(adsız {p['tur']})", 'tur': p['tur'], 'alan_km2': round(A, 3), 'lat': round(lat, 4), 'lon': round(lon, 4),
                 'merkeze_uzaklik_km': round(np.hypot(dx, dy), 1), 'yon_merkezden': sec, 'CPF_o_yon': round(cpf.get(sec, np.nan), 4),
                 'oran_ort_hucre': round(g.oran[m].mean(), 3) if m.any() else np.nan, 'hucre_n': int(m.sum())})
T = pd.DataFrame(rows).sort_values(['oran_ort_hucre', 'CPF_o_yon'], ascending=False)
T.to_csv(f'{H}/cikti/tesis_yon_tablosu.csv', index=False)
OUT['tesisler_ilk15'] = T[T.hucre_n >= 2].head(15).to_dict('records')
OUT['grid_disi_buyuk_tesisler'] = T[(T.hucre_n == 0) & ((T.alan_km2 > 0.3) | T.ad.str.contains('Organize|Endüstri|çöplü|Arıtma', case=False, na=False))][['ad', 'merkeze_uzaklik_km', 'yon_merkezden', 'CPF_o_yon']].to_dict('records')

# ---- Şekil ----
G = pd.read_csv(f'{H}/cikti/kaynak_isin_grid.csv')
gx, gy = np.sort(G.lon.unique()), np.sort(G.lat.unique())
Z = G.assign(oran=np.where(G.beklenen > 20, G.oran, np.nan)).pivot(index='lat', columns='lon', values='oran').reindex(index=gy, columns=gx)
fig, ax = plt.subplots(figsize=(9, 6.2))
pc = ax.pcolormesh(gx, gy, Z.values, cmap='RdBu_r', vmin=.4, vmax=1.6, shading='nearest', alpha=.85)
col = {'sanayi': 'k', 'atiksu': 'tab:green', 'depolama': 'tab:purple'}
for p in polys:
    ax.fill(p['xy'][:, 0], p['xy'][:, 1], fc='none', ec=col[p['tur']], lw=.6 if p['tur'] == 'sanayi' else 1.2)
lab = T[T.ad.str.contains('Organize|OSB|Endüstri|çöplü|Arıtma|Kojenerasyon|Gıda Sitesi', case=False, na=False)].drop_duplicates('ad')
for _, r in lab.iterrows():
    if 27.70 < r.lon < 27.95 and 41.08 < r.lat < 41.24:
        ax.annotate(r.ad.replace(' Sanayi Bölgesi', ' SB').replace('Organize', 'O.'), (r.lon, r.lat), fontsize=6.5,
                    xytext=(4, 4), textcoords='offset points', bbox=dict(fc='w', ec='none', alpha=.7, pad=.5))
ax.plot(c_lon, c_lat, 'k*', ms=9, label='şikayet merkezi')
for c, t in [('k', 'sanayi (OSM)'), ('tab:green', 'atıksu arıtma'), ('tab:purple', 'depolama')]: ax.plot([], [], c=c, label=t)
ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.set_xlim(27.70, 27.95); ax.set_ylim(41.08, 41.24)
ax.legend(loc='lower left', fontsize=7, frameon=True); fig.colorbar(pc, ax=ax, label='Gözlenen / beklenen rüzgâr-üstü ışın yoğunluğu', shrink=.8)
ax.set_title(f"Olası kaynak bölgeleri ve sanayi alanları\nsanayi hücrelerinde ort. oran {obs:.2f} (kaydırma testi p = {OUT['kaydirma_p']})")
fig.text(.01, .01, 'Poligonlar: © OpenStreetMap katkıcıları (ODbL)', fontsize=6)
fig.tight_layout(); fig.savefig(f'{H}/fig/7_kaynak_OSB.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/osb_test.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: v for k, v in OUT.items() if k not in ('tesisler_ilk15', 'grid_disi_buyuk_tesisler')}, ensure_ascii=False))
pd.set_option('display.width', 220); print(pd.DataFrame(OUT['tesisler_ilk15']).to_string()); print(pd.DataFrame(OUT['grid_disi_buyuk_tesisler']).to_string())
