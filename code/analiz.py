"""Makale 1 — Çorlu KODER koku epizotları ve atmosferik koşullar (ERA5).
Çalıştırma:  python -X utf8 analiz.py   (E:\\koder\\makale1 içinde)
Girdi : veri/User ID Masking Data.xlsx (maskeli şikayetler), era5_corlu.json (Open-Meteo ERA5 arşivi)
Çıktı : fig/*.png, cikti/*.csv, cikti/ozet.json
"""
import json, os, numpy as np, pandas as pd, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{H}/cikti', exist_ok=True); os.makedirs(f'{H}/fig', exist_ok=True)
OUT = {}
plt.rcParams.update({'font.size': 10, 'figure.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False})

# ---------------- 1. Şikayetler ----------------
m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)

def fix(v, lo, hi):  # kaybolmuş ondalık: 41155 -> 41.155
    v = pd.to_numeric(v, errors='coerce').astype(float).values
    for k in range(1, 8):
        w = v / 10**k
        v = np.where((v > hi) & (w >= lo) & (w <= hi), w, v)
    return v
m['lat'], m['lon'] = fix(m.Latitude, 40.9, 41.4), fix(m.Longitude, 27.4, 28.2)
m['xy_ok'] = m.lat.between(41.05, 41.30) & m.lon.between(27.60, 28.05)  # Çorlu çevresi ~25 km
OUT['n_sikayet'] = len(m); OUT['n_kullanici'] = int(m.Username.nunique()); OUT['n_koordinat_gecerli'] = int(m.xy_ok.sum())

# ---------------- 2. ERA5 ----------------
e = json.load(open(f'{H}/era5_corlu.json', encoding='utf-8'))['hourly']
w = pd.DataFrame(e); w['t'] = pd.to_datetime(w.pop('time')); w = w.set_index('t')
w.columns = ['T', 'RH', 'WS', 'WD', 'P', 'BLH', 'PR', 'CC']
t0, t1 = m.dt.min().floor('D'), m.dt.max().ceil('D')
w = w.loc[t0:t1]
hr = m.set_index('dt').resample('h').size().reindex(w.index, fill_value=0).rename('n')
d = w.join(hr)
# 3 saatlik geri-bakışlı ortalama: şikayet kişinin son saat(ler)deki maruziyetini yansıtır
for c in ['T', 'RH', 'WS', 'BLH']: d[c + '3'] = d[c].rolling(3, min_periods=1).mean()
u, v = -d.WS * np.sin(np.radians(d.WD)), -d.WS * np.cos(np.radians(d.WD))
d['WD3'] = (np.degrees(np.arctan2(-u.rolling(3, 1).mean(), -v.rolling(3, 1).mean())) + 360) % 360
d['hour'], d['dow'], d['month'], d['year'] = d.index.hour, d.index.dayofweek, d.index.month, d.index.year

# ---------------- 3. Epizot tanımları (günlük) ----------------
D = d.n.resample('D').sum().to_frame('n')
D['E15'] = D.n >= 15                                   # sabit eşik (önceki yayın)
b = D.n.shift(3).rolling(7, min_periods=7)              # EARS C2: t-9..t-3 taban, 2 gün koruma
D['c2'] = (D.n - b.mean()) / b.std().clip(lower=1)
D['EC2'] = (D.c2 > 3) & (D.n >= 5)
med = D.n.shift(1).rolling(28, min_periods=14).median()  # robust 28 günlük taban
D['base'] = med
D['EPois'] = (stats.poisson.sf(D.n - 1, med.clip(lower=1)) < 0.001) & (D.n >= 5)
for k in ['EC2', 'EPois']:
    a, bb = D.E15, D[k]
    OUT[f'kappa_E15_{k}'] = round(float(((a == bb).mean() - (a.mean() * bb.mean() + (1 - a.mean()) * (1 - bb.mean()))) /
                                         (1 - (a.mean() * bb.mean() + (1 - a.mean()) * (1 - bb.mean())))), 3)
for k in ['E15', 'EC2', 'EPois']:
    OUT[f'gun_{k}'] = int(D[k].sum()); OUT[f'pay_sikayet_{k}'] = round(float(D.n[D[k]].sum() / D.n.sum()), 3)
# ardışık epizot günlerini olaylara grupla (1 günlük boşluk tolere)
ev = D.index[D.E15]
grp = (pd.Series(ev).diff().dt.days.fillna(99) > 2).cumsum().values
E = pd.DataFrame({'gun': ev, 'olay': grp, 'n': D.n[ev].values}).groupby('olay').agg(
    bas=('gun', 'min'), son=('gun', 'max'), gun_sayisi=('gun', 'size'), toplam=('n', 'sum'), pik=('n', 'max'))
E.to_csv(f'{H}/cikti/epizot_olaylari_E15.csv', index=False)
OUT['olay_sayisi_E15'] = len(E); OUT['olay_sure_medyan_gun'] = float(E.gun_sayisi.median())
D.to_csv(f'{H}/cikti/gunluk_seri.csv')

fig, ax = plt.subplots(figsize=(11, 3.2))
ax.bar(D.index, D.n, width=1, color='0.6', lw=0)
ax.scatter(D.index[D.E15], D.n[D.E15], s=10, c='C3', label='≥15/gün', zorder=3)
ax.scatter(D.index[D.EPois & ~D.E15], D.n[D.EPois & ~D.E15], s=10, c='C0', label='yalnız Poisson-taban epizodu', zorder=3)
ax.set_ylabel('Günlük şikayet'); ax.legend(frameon=False); ax.set_title('Günlük şikayet serisi ve epizot günleri')
fig.tight_layout(); fig.savefig(f'{H}/fig/1_gunluk_seri.png'); plt.close()

# ---------------- 4. Gün içi profil vs BLH ----------------
prof = d.groupby('hour').agg(n=('n', 'mean'), BLH=('BLH', 'median'), WS=('WS', 'median'))
prof['n'] = prof.n / prof.n.sum() * 100
OUT['spearman_saat_profili_n_BLH'] = round(float(stats.spearmanr(prof.n, prof.BLH)[0]), 3)
fig, ax = plt.subplots(figsize=(6.5, 3.5)); ax2 = ax.twinx()
ax.bar(prof.index, prof.n, color='C3', alpha=.7); ax.set_ylabel('Şikayetlerin payı (%)', color='C3')
ax2.plot(prof.index, prof.BLH, 'k-o', ms=3); ax2.set_ylabel('Medyan sınır tabaka yüksekliği (m)')
ax2.spines['right'].set_visible(True); ax.set_xlabel('Saat (yerel)'); ax.set_xticks(range(0, 24, 3))
ax.set_title('Gün içi şikayet dağılımı ve ERA5 sınır tabaka yüksekliği'); fig.tight_layout(); fig.savefig(f'{H}/fig/2_gunici_BLH.png'); plt.close()

# ---------------- 5. Epizot vs normal gün meteorolojisi (Tem–Eki, mevsim kontrollü) ----------------
night = d[(d.hour >= 21) | (d.hour <= 6)]
nd = night.groupby(night.index.normalize() - pd.to_timedelta((night.hour <= 6).astype(int), 'D')).agg(
    BLH_gece=('BLH', 'mean'), WS_gece=('WS', 'mean'), RH_gece=('RH', 'mean'))
day = d.resample('D').agg({'T': 'max', 'PR': 'sum', 'CC': 'mean'}).rename(columns={'T': 'Tmax'})
DM = D.join(nd).join(day); DM['month'] = DM.index.month; DM['year'] = DM.index.year
S = DM[DM.month.between(7, 10)].dropna()
cmp = []
for c, lab in [('BLH_gece', 'Gece BLH (m)'), ('WS_gece', 'Gece rüzgâr (m/s)'), ('RH_gece', 'Gece RH (%)'), ('Tmax', 'Tmax (°C)'), ('PR', 'Yağış (mm)')]:
    a, bb = S[c][S.E15], S[c][~S.E15]
    cmp.append({'degisken': lab, 'epizot_medyan': round(a.median(), 2), 'normal_medyan': round(bb.median(), 2),
                'MannWhitney_p': float(f'{stats.mannwhitneyu(a, bb).pvalue:.2g}'), 'n_epizot': len(a), 'n_normal': len(bb)})
cmp = pd.DataFrame(cmp); cmp.to_csv(f'{H}/cikti/epizot_vs_normal_TemEki.csv', index=False); OUT['epizot_vs_normal'] = cmp.to_dict('records')
fig, axs = plt.subplots(1, 4, figsize=(11, 3))
for ax, (c, lab) in zip(axs, [('BLH_gece', 'Gece BLH (m)'), ('WS_gece', 'Gece rüzgâr (m/s)'), ('RH_gece', 'Gece RH (%)'), ('Tmax', 'Tmax (°C)')]):
    ax.boxplot([S[c][~S.E15], S[c][S.E15]], tick_labels=['Normal', 'Epizot'], widths=.6, showfliers=False)
    ax.set_title(lab, fontsize=9)
fig.suptitle('Temmuz–Ekim: epizot (≥15/gün) ve normal günlerde gece koşulları', fontsize=10); fig.tight_layout(); fig.savefig(f'{H}/fig/3_epizot_meteoroloji.png'); plt.close()

# günlük lojistik model: epizot ~ gece BLH + gece rüzgâr + Tmax + RH + ay + yıl
DM['lBLH'] = np.log(DM.BLH_gece.clip(lower=10))
lg = smf.logit('E15 ~ lBLH + WS_gece + Tmax + RH_gece + C(month) + C(year)', data=DM.dropna().assign(E15=lambda x: x.E15.astype(int))).fit(disp=0, maxiter=200)
OUT['logit_OR'] = {k: [round(float(np.exp(lg.params[k])), 3), round(float(np.exp(lg.conf_int().loc[k, 0])), 3), round(float(np.exp(lg.conf_int().loc[k, 1])), 3), float(f'{lg.pvalues[k]:.2g}')]
                   for k in ['lBLH', 'WS_gece', 'Tmax', 'RH_gece']}

# ---------------- 6. Saatlik negatif binom model ----------------
d['lBLH3'] = np.log(d.BLH3.clip(lower=10)); d['sWD'], d['cWD'] = np.sin(np.radians(d.WD3)), np.cos(np.radians(d.WD3))
for k in (1, 2):
    d[f's{k}'], d[f'c{k}'] = np.sin(2 * np.pi * k * d.hour / 24), np.cos(2 * np.pi * k * d.hour / 24)
dd = d.dropna(subset=['lBLH3', 'WS3', 'T3', 'RH3'])
f_base = 'n ~ C(dow) + C(month) + C(year)'
f_met = f_base + ' + lBLH3 + WS3 + T3 + RH3 + sWD + cWD'
f_full = f_met + ' + s1 + c1 + s2 + c2'
res = {}
# NB2: aşırı yayılım (alpha) tam modelden ML ile; ardından sabit alpha'lı GLM + gün düzeyinde kümelenmiş SE
# alpha: Cameron–Trivedi yardımcı regresyonu ((y-mu)^2 - y)/mu = alpha*mu  (Poisson uyumundan)
po = smf.glm(f_full, data=dd, family=sm.families.Poisson()).fit()
mu, y = po.mu, dd.n.values
alpha = float(sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit().params[0]); OUT['NB_alpha'] = round(alpha, 3)
grp_day = dd.index.normalize().factorize()[0]
for name, f in [('takvim', f_base), ('takvim+saat', f_base + ' + s1 + c1 + s2 + c2'), ('takvim+meteo', f_met), ('takvim+meteo+saat', f_full)]:
    res[name] = smf.glm(f, data=dd, family=sm.families.NegativeBinomial(alpha=alpha)).fit(cov_type='cluster', cov_kwds={'groups': grp_day})
OUT['NB_AIC'] = {k: round(float(r.aic), 1) for k, r in res.items()}
r = res['takvim+meteo+saat']
iqr = {'lBLH3': dd.lBLH3.quantile(.75) - dd.lBLH3.quantile(.25), 'WS3': dd.WS3.quantile(.75) - dd.WS3.quantile(.25),
       'T3': dd.T3.quantile(.75) - dd.T3.quantile(.25), 'RH3': dd.RH3.quantile(.75) - dd.RH3.quantile(.25)}
lab = {'lBLH3': 'Sınır tabaka yüksekliği (log)', 'WS3': 'Rüzgâr hızı', 'T3': 'Sıcaklık', 'RH3': 'Bağıl nem'}
irr = []
for mdl in ['takvim+meteo', 'takvim+meteo+saat']:
    rr = res[mdl]; ci = rr.conf_int()
    for k in iqr:
        irr.append({'model': mdl, 'degisken': lab[k], 'IRR_IQR': np.exp(rr.params[k] * iqr[k]),
                    'alt': np.exp(ci.loc[k, 0] * iqr[k]), 'ust': np.exp(ci.loc[k, 1] * iqr[k]), 'p': rr.pvalues[k]})
irr = pd.DataFrame(irr).round(4); irr.to_csv(f'{H}/cikti/NB_IRR_IQR.csv', index=False); OUT['NB_IRR_IQR'] = irr.to_dict('records')
fig, ax = plt.subplots(figsize=(6.5, 3))
for i, (mdl, col, off) in enumerate([('takvim+meteo', 'C0', -.12), ('takvim+meteo+saat', 'C3', .12)]):
    s = irr[irr.model == mdl].reset_index(drop=True)
    ax.errorbar(s.IRR_IQR, np.arange(len(s)) + off, xerr=[s.IRR_IQR - s.alt, s.ust - s.IRR_IQR], fmt='o', c=col, label=mdl, capsize=3)
ax.axvline(1, c='k', lw=.8); ax.set_yticks(range(4)); ax.set_yticklabels(s.degisken); ax.set_xscale('log'); ax.set_xticks([.5, .6, .8, 1, 1.5, 2]); ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f')); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('Saatlik şikayet oranı çarpanı (IQR artışı başına, %95 GA)'); ax.legend(frameon=False, fontsize=8)
ax.set_title('Negatif binom model: meteorolojinin etkisi'); fig.tight_layout(); fig.savefig(f'{H}/fig/4_NB_IRR.png'); plt.close()

# ---------------- 7. Rüzgâr yönü: koşullu olasılık (CPF) ----------------
sec = (np.floor(((d.WD3 + 11.25) % 360) / 22.5)).astype(int)
calm = d.WS3 < 1.0
thr = d.n[d.n > 0].quantile(.9)  # yoğun saat eşiği
cp = pd.DataFrame({'sec': sec[~calm], 'hit': (d.n[~calm] >= max(thr, 3))}).groupby('sec').hit.agg(['mean', 'size'])
OUT['CPF_esik_saatlik'] = float(max(thr, 3)); OUT['sakin_saat_orani'] = round(float(calm.mean()), 3)
OUT['sakin_vs_degil_saatlik_ort_sikayet'] = [round(float(d.n[calm].mean()), 4), round(float(d.n[~calm].mean()), 4)]
names = ['K', 'KKD', 'KD', 'DKD', 'D', 'DGD', 'GD', 'GGD', 'G', 'GGB', 'GB', 'BGB', 'B', 'BKB', 'KB', 'KKB']
cp.index = [names[i] for i in cp.index]; cp.to_csv(f'{H}/cikti/CPF_yon.csv'); OUT['CPF'] = cp['mean'].round(4).to_dict()
# bivariate polar: hız x yön ortalama şikayet
fig = plt.figure(figsize=(9, 4))
ax = fig.add_subplot(121, projection='polar'); ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
th = np.radians(np.arange(16) * 22.5)
ax.bar(th, cp['mean'].reindex(names).values, width=np.radians(22.5), color='C3', alpha=.75, edgecolor='w')
ax.set_yticklabels([]); ax.set_xticks(th[::2]); ax.set_xticklabels(names[::2]); ax.set_title(f'CPF: yoğun saat (≥{max(thr,3):.0f} şikayet) olasılığı\nrüzgârın geldiği yöne göre', fontsize=9)
ax = fig.add_subplot(122, projection='polar'); ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
wsb = np.arange(0, 9, 1.0); wdb = np.arange(0, 361, 22.5)
g = d[d.WS3 < 9].assign(wb=lambda x: pd.cut(x.WS3, wsb), db=lambda x: pd.cut((x.WD3 + 11.25) % 360, wdb))
pv = g.groupby(['db', 'wb']).n.agg(['mean', 'size']); pv.loc[pv['size'] < 30, 'mean'] = np.nan
Z = pv['mean'].unstack().values
pc = ax.pcolormesh(np.radians(wdb - 11.25), wsb, Z.T, cmap='YlOrRd', shading='flat'); ax.set_xticks(th[::2]); ax.set_xticklabels(names[::2])
ax.set_title('Ortalama saatlik şikayet\n(yarıçap: rüzgâr hızı m/s)', fontsize=9); fig.colorbar(pc, ax=ax, pad=.1, shrink=.7)
fig.tight_layout(); fig.savefig(f'{H}/fig/5_ruzgar_CPF_polar.png'); plt.close()

# ---------------- 8. Kaynak bölgesi: rüzgâr-üstü ışın yoğunluğu (permütasyon normalizasyonlu) ----------------
mm = m[m.xy_ok].copy(); mm['hh'] = mm.dt.dt.floor('h')
mm = mm.join(d[['WS3', 'WD3']], on='hh').dropna(subset=['WD3'])
mm = mm[mm.WS3 >= 1.0]
lat0 = 41.16; kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57          # km/derece
gx = np.arange(27.60, 28.05, 0.004); gy = np.arange(41.05, 41.30, 0.003)   # ~330 m hücre
def ray_density(lat, lon, wd, L=6.0, step=0.25):
    s = np.arange(step, L + 1e-9, step)
    X = lon[:, None] + np.sin(np.radians(wd))[:, None] * s / kx   # rüzgârın GELDİĞİ yöne doğru
    Y = lat[:, None] + np.cos(np.radians(wd))[:, None] * s / ky
    H2, _, _ = np.histogram2d(Y.ravel(), X.ravel(), bins=[gy, gx]); return H2
obs = ray_density(mm.lat.values, mm.lon.values, mm.WD3.values)
rng = np.random.default_rng(1); null = np.zeros_like(obs); NP = 200
for _ in range(NP): null += ray_density(mm.lat.values, mm.lon.values, rng.permutation(mm.WD3.values))
null /= NP
ratio = np.where(null > 5, obs / null, np.nan)
OUT['kaynak_isin_n_sikayet'] = len(mm)
iy, ix = np.unravel_index(np.nanargmax(np.where(null > 20, ratio, np.nan)), ratio.shape)
OUT['kaynak_max_oran_hucre'] = {'lat': round(float(gy[iy] + .0015), 4), 'lon': round(float(gx[ix] + .002), 4), 'oran': round(float(ratio[iy, ix]), 2)}
cells = pd.DataFrame([(gy[i] + .0015, gx[j] + .002, obs[i, j], null[i, j], ratio[i, j]) for i in range(len(gy) - 1) for j in range(len(gx) - 1)],
                     columns=['lat', 'lon', 'gozlenen', 'beklenen', 'oran']).dropna()
cells.to_csv(f'{H}/cikti/kaynak_isin_grid.csv', index=False)
OUT['kaynak_top10_hucre'] = cells[cells.beklenen > 20].nlargest(10, 'oran').round(4).to_dict('records')
fig, ax = plt.subplots(figsize=(7.5, 5))
pc = ax.pcolormesh(gx, gy, np.where(null > 20, ratio, np.nan), cmap='RdBu_r', vmin=0.4, vmax=1.6, shading='flat')
ax.scatter(mm.lon, mm.lat, s=1, c='k', alpha=.15, label='şikayet konumu')
ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.set_xlim(27.70, 27.95); ax.set_ylim(41.08, 41.24)
fig.colorbar(pc, ax=ax, label='Gözlenen / beklenen rüzgâr-üstü ışın yoğunluğu')
ax.set_title('Rüzgâr-üstü geri izleme: olası kaynak bölgeleri\n(>1 = rastgele rüzgâr yönüne göre fazla)'); ax.legend(loc='lower left', frameon=False, markerscale=8)
fig.tight_layout(); fig.savefig(f'{H}/fig/6_kaynak_bolgesi.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/ozet.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
