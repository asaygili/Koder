"""Makale 1 — ek analizler (revizyon).
A. Çalışma alanı haritası (fig/0_calisma_alani.png)
B. Koku tanımı, şiddet ve hedonik ton: kuzeydoğu koridorundan gelen yörüngeler vs diğerleri (fig/13_koku_turu_koridor.png)
C. Gece havalanma katsayısı (BLH × rüzgâr) ve epizot öngörülebilirliği, yıl bloklu çapraz doğrulama (fig/14_havalanma_epizot.png)
D. Katılım: aylık şikayet ve aktif kullanıcı (fig/15_katilim.png)
Çalıştırma: python -X utf8 ek_analiz.py   (İngilizce şekiller: python -X utf8 fig_en.py ek_analiz.py)
Çıktı: cikti/ek_analiz.json
"""
import json, os, numpy as np, pandas as pd, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from tesis import tesisler, mask_for, hit, kx, ky
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); OUT = {}
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False})
C0 = (41.155, 27.822)   # Çorlu merkezi

# ---- şikayetler (analiz.py ile aynı temizlik) ----
m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)
def fix(v, lo, hi):
    v = pd.to_numeric(v, errors='coerce').astype(float).values
    for k in range(1, 8):
        w = v / 10**k; v = np.where((v > hi) & (w >= lo) & (w <= hi), w, v)
    return v
m['lat'], m['lon'] = fix(m.Latitude, 40.9, 41.4), fix(m.Longitude, 27.4, 28.2)
D = pd.read_csv(f'{H}/cikti/gunluk_seri.csv', index_col=0, parse_dates=True)
m['epizot'] = m.dt.dt.normalize().isin(D.index[D.E15])
GRP = {'Kimyasal / çözücü / plastik': ['Kimyasal', 'Plastik', 'Gaz', 'Yağ-Petrokimyasal-Akaryakıt benzeri', 'Asfalt-Lastik', 'Yakıt', 'Yağ',
                                        'Oje-aseton benzeri koku', 'Yapıştırıcı kokusu', 'Boya', 'Klor'],
       'Kükürtlü': ['Kükürt – kibrit benzeri', 'Çürük yumurta', 'Sülfür', 'Lahana çorbası', 'Çürük lahana'],
       'Atık / atıksu': ['Çürümüş atık', 'Atıksu', 'Kanalizasyon', 'Biyogaz', 'Taze atık', 'Çöp kutusu', 'Sızıntı suyu', 'Çamur',
                         'Çöp arabası', 'Organik gübre', 'Ölü hayvan', 'Amonyak'],
       'Yanma': ['Baca (yanmış odun)', 'Trafik-lastik kokusu'], 'Deri': ['Deri']}
inv = {t: g for g, ts in GRP.items() for t in ts}
m['grup'] = m['Odour Type'].map(inv).fillna('Bilinmiyor / diğer')
GORDER = list(GRP) + ['Bilinmiyor / diğer']
OUT['koku_grup_pay'] = m.grup.value_counts(normalize=True).round(3).to_dict()
fac = tesisler()

# ================= A. Çalışma alanı haritası =================
mm = m[m.lat.between(41.05, 41.30) & m.lon.between(27.60, 28.05)]
fig, ax = plt.subplots(figsize=(7.5, 5.6))
hb = ax.hexbin(mm.lon, mm.lat, gridsize=70, bins='log', mincnt=1, cmap='YlOrRd', extent=(27.55, 28.20, 41.02, 41.38), zorder=2)
col = {'sanayi': '0.25', 'atiksu': 'tab:green', 'depolama': 'tab:purple'}
for f in fac.values():
    for xy in f['xy']: ax.fill(xy[:, 0], xy[:, 1], fc='0.80' if f['tur'] == 'sanayi' else 'none', ec=col[f['tur']], lw=.5, zorder=1)
LAB = {'Velimeşe Organize Sanayi Bölgesi': 'Velimeşe OSB', 'Veliköy Organize Sanayi Bölgesi': 'Veliköy OSB',
       'Yalıboyu Organize Sanayi Bölgesi': 'Yalıboyu OSB', 'Kapaklı Organize Sanayi Bölgesi': 'Kapaklı OSB',
       'Çerkezköy Organize Sanayi Bölgesi': 'Çerkezköy OSB', 'Çerkezköy Özel Endüstri Bölgesi': 'Çerkezköy ÖEB',
       'Çorlu 1. Organize Sanayi Bölgesi': 'Çorlu 1. OSB', 'Çorlu Deri Organize Sanayi Bölgesi (OSB)': 'Çorlu Deri OSB',
       'Ergene 1 Organize Sanayi Bölgesi': 'Ergene 1 OSB', 'Ergene 2 Organize Sanayi Bölgesi': 'Ergene 2 OSB', 'Çorlu çöplüğü': 'Çorlu çöplüğü'}
OFS = {'Kapaklı OSB': (-30, -4), 'Çerkezköy ÖEB': (28, 2), 'Çorlu Deri OSB': (-30, 6), 'Çorlu çöplüğü': (18, 10), 'Çorlu 1. OSB': (10, -10)}   # etiket çakışmaları
for k, s in LAB.items():
    if k in fac:
        V_ = np.vstack(fac[k]['xy']); ax.annotate(s, (V_[:, 0].mean(), V_[:, 1].mean()), xytext=OFS.get(s, (0, 0)), textcoords='offset points', fontsize=7, ha='center', zorder=4,
                                                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.75))
ax.plot(C0[1], C0[0], 'k*', ms=11, zorder=5); ax.annotate('Çorlu', (C0[1], C0[0]), xytext=(-24, -12), textcoords='offset points', fontsize=9, weight='bold')
ax.plot(27.75, 41.25, 's', mfc='none', mec='b', ms=8, zorder=5); ax.annotate('ERA5', (27.75, 41.25), xytext=(6, 4), textcoords='offset points', fontsize=7, color='b')
ax.annotate('', xy=(28.02, 41.27), xytext=(27.86, 41.17), arrowprops=dict(arrowstyle='<-', lw=1.6, color='tab:red', alpha=.7), zorder=3)
ax.text(27.94, 41.205, 'KD koridoru', color='tab:red', rotation=32, fontsize=8, ha='center')
x0, y0 = 27.58, 41.04; ax.plot([x0, x0 + 10 / kx], [y0, y0], 'k-', lw=2); ax.text(x0 + 5 / kx, y0 + .006, '10 km', ha='center', fontsize=7)
ax.annotate('K', xy=(28.17, 41.36), xytext=(28.17, 41.32), ha='center', fontsize=9, arrowprops=dict(arrowstyle='-|>', color='k'))
ax.set_aspect(1 / np.cos(np.radians(41.16))); ax.set_xlim(27.55, 28.20); ax.set_ylim(41.02, 41.38)
ax.set_xlabel('Boylam (°D)'); ax.set_ylabel('Enlem (°K)')
fig.colorbar(hb, ax=ax, shrink=.7, label='Şikayet sayısı (hücre başına)')
ax.set_title('Çalışma alanı: şikayet yoğunluğu ve sanayi alanları')
fig.text(.01, .01, '© OpenStreetMap katkıcıları (ODbL)', fontsize=6)
fig.tight_layout(); fig.savefig(f'{H}/fig/0_calisma_alani.png'); plt.close()

# ================= B. Koridor yörüngeleri ve koku tanımı =================
# geri_yorunge.py ile aynı kinematik şema (ERA5 10 m, 6 sa, 5 dk, RK2) — yalnız gözlenen yörüngeler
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
    bil = lambda A, kk: (1 - a) * (1 - b) * A[kk, i, j] + (1 - a) * b * A[kk, i, j + 1] + a * (1 - b) * A[kk, i + 1, j] + a * b * A[kk, i + 1, j + 1]
    return (1 - c) * bil(U, k) + c * bil(U, k + 1), (1 - c) * bil(V, k) + c * bil(V, k + 1)
def back(lat, lon, th, hours=6, dt=5 / 60):
    n = int(hours / dt); P = np.empty((len(lat), n + 1, 2)); P[:, 0, 0], P[:, 0, 1] = lat, lon; la, lo, t = lat.copy(), lon.copy(), th.copy()
    for s in range(1, n + 1):
        u1, v1 = wind(t, la, lo); lam, lom = la - v1 * 3.6 * dt / 2 / ky, lo - u1 * 3.6 * dt / 2 / kx
        u2, v2 = wind(t - dt / 2, lam, lom); la, lo, t = la - v2 * 3.6 * dt / ky, lo - u2 * 3.6 * dt / kx, t - dt
        P[:, s, 0], P[:, s, 1] = la, lo
    return P
b = mm.copy(); th0 = ((b.dt - times[0]) / pd.Timedelta(hours=1)).values; ok = (th0 > 6) & (th0 < len(times) - 1); b, th0 = b[ok], th0[ok]
P = back(b.lat.values, b.lon.values, th0)
KOR = ['Velimeşe Organize Sanayi Bölgesi', 'Veliköy Organize Sanayi Bölgesi', 'Yalıboyu Organize Sanayi Bölgesi', 'Kapaklı Organize Sanayi Bölgesi',
       'Çerkezköy Organize Sanayi Bölgesi', 'Çerkezköy Özel Endüstri Bölgesi', 'Çerkezköy Organize Sanayi Bölgesi Endüstriyel Atıksu Arıtma Tesisi']
kor = np.zeros(len(b), bool)
for k in KOR: kor |= hit(P, mask_for(fac[k])).any(1)
b['koridor'] = kor; OUT['koridor_isabet_payi'] = round(float(kor.mean()), 3); OUT['n_yorunge'] = len(b)
ct = pd.crosstab(b.koridor, b.grup)[GORDER]; chi = stats.chi2_contingency(ct)
OUT['koku_grup_koridor'] = {'pay_koridor': (ct.loc[True] / ct.loc[True].sum()).round(3).to_dict(),
                            'pay_diger': (ct.loc[False] / ct.loc[False].sum()).round(3).to_dict(),
                            'chi2': round(float(chi[0]), 1), 'df': int(chi[2]), 'p': float(f'{chi[1]:.2g}'),
                            'cramer_v': round(float(np.sqrt(chi[0] / ct.values.sum() / (min(ct.shape) - 1))), 3)}
# kimyasal grup için oran ve %95 GA (Wald)
a_, n1 = ct.loc[True, GORDER[0]], ct.loc[True].sum(); c_, n0 = ct.loc[False, GORDER[0]], ct.loc[False].sum()
rr = (a_ / n1) / (c_ / n0); se = np.sqrt(1 / a_ - 1 / n1 + 1 / c_ - 1 / n0)
OUT['kimyasal_RR_koridor'] = [round(float(rr), 3), round(float(rr * np.exp(-1.96 * se)), 3), round(float(rr * np.exp(1.96 * se)), 3)]
Iy = pd.to_numeric(b['Odour Intensity'], errors='coerce'); Ht = pd.to_numeric(b['Hedonic Tone'], errors='coerce')
OUT['siddet'] = {'koridor_ort': round(float(Iy[kor].mean()), 2), 'diger_ort': round(float(Iy[~kor].mean()), 2),
                 'koridor_pay6': round(float((Iy[kor] == 6).mean()), 3), 'diger_pay6': round(float((Iy[~kor] == 6).mean()), 3),
                 'MW_p': float(f'{stats.mannwhitneyu(Iy[kor].dropna(), Iy[~kor].dropna())[1]:.2g}')}
OUT['hedonik'] = {'koridor_ort': round(float(Ht[kor].mean()), 2), 'diger_ort': round(float(Ht[~kor].mean()), 2),
                  'MW_p': float(f'{stats.mannwhitneyu(Ht[kor].dropna(), Ht[~kor].dropna())[1]:.2g}')}
# kullanıcıya göre düzeltilmiş: kullanıcı sabit etkili doğrusal olasılık modeli (kimyasal ~ koridor)
bb = b.assign(kim=(b.grup == GORDER[0]).astype(float), kor=b.koridor.astype(float))
bb = bb[bb.groupby('Username').Username.transform('size') >= 2]
fe = smf.ols('kim ~ kor + C(Username)', bb).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(bb.Username)[0]})
OUT['kimyasal_koridor_kullanici_FE'] = {'beta_yuzde_puan': round(float(fe.params['kor'] * 100), 1),
                                        'GA95': [round(float(x * 100), 1) for x in fe.conf_int().loc['kor']], 'p': float(f'{fe.pvalues["kor"]:.2g}'), 'n': len(bb)}
# epizot günleri içinde de
e_ = b[b.epizot]; cte = pd.crosstab(e_.koridor, e_.grup == GORDER[0])
OUT['kimyasal_pay_epizot'] = {'koridor': round(float(cte.loc[True, True] / cte.loc[True].sum()), 3), 'diger': round(float(cte.loc[False, True] / cte.loc[False].sum()), 3)}

fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={'width_ratios': [1.6, 1]})
pk, pd_ = ct.loc[True] / ct.loc[True].sum() * 100, ct.loc[False] / ct.loc[False].sum() * 100
yy = np.arange(len(GORDER)); axs[0].barh(yy + .2, pk.values, .4, color='tab:red', label=f'KD koridorundan geçen (n = {int(n1)})')
axs[0].barh(yy - .2, pd_.values, .4, color='0.6', label=f'Diğer (n = {int(n0)})')
axs[0].set_yticks(yy); axs[0].set_yticklabels(GORDER); axs[0].invert_yaxis(); axs[0].set_xlabel('Şikayetlerin payı (%)'); axs[0].legend(frameon=False, fontsize=7, loc='lower right')
axs[0].set_title(f'Koku tanımı (χ² = {chi[0]:.0f}, p < 0,001)', fontsize=9)
lv = np.arange(1, 7); hk = [(Iy[kor] == v).mean() * 100 for v in lv]; hd = [(Iy[~kor] == v).mean() * 100 for v in lv]
axs[1].bar(lv + .2, hk, .4, color='tab:red', label='KD koridoru'); axs[1].bar(lv - .2, hd, .4, color='0.6', label='Diğer')
axs[1].set_xlabel('Bildirilen şiddet (1–6)'); axs[1].set_ylabel('Şikayetlerin payı (%)'); axs[1].set_title('Koku şiddeti', fontsize=9); axs[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f'{H}/fig/13_koku_turu_koridor.png'); plt.close()

# ================= C. Havalanma katsayısı ve epizot öngörülebilirliği =================
e = json.load(open(f'{H}/era5_corlu.json', encoding='utf-8'))['hourly']
w = pd.DataFrame(e); w['t'] = pd.to_datetime(w.pop('time')); w = w.set_index('t'); w.columns = ['T', 'RH', 'WS', 'WD', 'P', 'BLH', 'PR', 'CC']
w['VC'] = w.BLH * w.WS   # m² s⁻¹ (ERA5 rüzgâr m/s)
ng = w[(w.index.hour >= 21) | (w.index.hour < 6)].copy(); ng['gun'] = (ng.index - pd.Timedelta(hours=6)).normalize() + pd.Timedelta(days=1)
# 21:00(d-1)–06:00(d) gecesi, d gününe atanır? Şikayetlerin çoğu 21–08 arası: gece d akşamı → d günü ve d+1 sabahı. Basit tutmak için d akşamı + d+1 sabahı = d gecesi:
ng['gun'] = (ng.index - pd.Timedelta(hours=12)).normalize()
N = ng.groupby('gun').agg(VC=('VC', 'mean'), BLH=('BLH', 'mean'), WS=('WS', 'mean'), RH=('RH', 'mean'))
N['Tmax'] = w['T'].resample('D').max()
X = D[['n', 'E15', 'EPois']].join(N, how='inner').dropna()
X = X[X.index <= D.index.max()]; X['lVC'] = np.log(X.VC); X['month'] = X.index.month; X['year'] = X.index.year

OUT['VC_medyan_epizot_diger'] = [round(float(X.VC[X.E15].median()), 0), round(float(X.VC[~X.E15].median()), 0),
                                 float(f'{stats.mannwhitneyu(X.VC[X.E15], X.VC[~X.E15])[1]:.2g}')]
OUT['VC_esik_kullanilan'] = 'gece 21–06 ort.; gün d = d akşamı + d+1 sabahı'
X['dec'] = pd.qcut(X.VC, 10, labels=False) + 1
dec = X.groupby('dec').agg(VC=('VC', 'median'), p=('E15', 'mean'), k=('E15', 'sum'), n=('E15', 'size'), cnt=('n', 'mean'))
ci = np.array([stats.beta.ppf([.025, .975], k + .5, n - k + .5) for k, n in zip(dec.k, dec.n)])
OUT['VC_desil'] = dec.round(3).reset_index().to_dict('records')
OUT['VC_alt_ust_desil_oran'] = round(float(dec.p.iloc[0] / max(dec.p.iloc[-1], 1e-9)), 1)
# yıl bloklu çapraz doğrulama (bir yılı dışarıda bırak)
FORM = {'Takvim': 'E15 ~ C(month) + C(year)', 'Takvim + VC': 'E15 ~ C(month) + C(year) + lVC',
        'Takvim + meteoroloji': 'E15 ~ C(month) + C(year) + lVC + RH + Tmax'}
X['E15i'] = X.E15.astype(int); pred = {k: pd.Series(np.nan, X.index) for k in FORM}
for yr in sorted(X.year.unique()):
    tr, te = X[X.year != yr], X[X.year == yr]
    if te.E15.sum() == 0: continue
    for k, f in FORM.items():
        # test yılı eğitimde yok: yıl etkisi yerine eğitim yıllarının ortalaması (yıl terimi çıkarılır)
        f2 = f.replace(' + C(year)', ''); r = smf.logit(f2.replace('E15', 'E15i'), tr).fit(disp=0)
        pred[k][te.index] = r.predict(te)
msk = pred['Takvim'].notna(); OUT['CV_yillar'] = sorted(X.year[msk].unique().tolist())
OUT['AUC_yil_bloklu'] = {k: round(float(roc_auc_score(X.E15i[msk], p[msk])), 3) for k, p in pred.items()}
# yıl içi (yıl sabit etkili, rastgele 5 katlı) — katılım düzeyi bilindiğinde
rng = np.random.default_rng(11); fold = rng.integers(0, 5, len(X)); pin = {k: pd.Series(np.nan, X.index) for k in FORM}
for f_ in range(5):
    tr, te = X[fold != f_], X[fold == f_]
    for k, f in FORM.items():
        r = smf.logit(f.replace('E15', 'E15i'), tr).fit(disp=0, method='bfgs', maxiter=500); pin[k][te.index] = r.predict(te)
OUT['AUC_5kat'] = {k: round(float(roc_auc_score(X.E15i, p)), 3) for k, p in pin.items()}
# tam örneklem logit (yorum için)
r = smf.logit('E15i ~ C(month) + C(year) + lVC + RH + Tmax', X).fit(disp=0, method='bfgs', maxiter=500)
iqr = X.lVC.quantile(.75) - X.lVC.quantile(.25)
# doğrusal olmayan ilişki: mevsim ve yıl düzeltmeli kuadratik log(VC) ve beşli dilimler
r2 = smf.logit('E15i ~ C(month) + C(year) + lVC + I(lVC**2)', X).fit(disp=0, method='bfgs', maxiter=1000)
OUT['logit_VC_kuadratik'] = {'b1': round(float(r2.params['lVC']), 3), 'p1': float(f"{r2.pvalues['lVC']:.2g}"), 'b2': round(float(r2.params['I(lVC ** 2)']), 3),
                             'p2': float(f"{r2.pvalues['I(lVC ** 2)']:.2g}"), 'tepe_VC': round(float(np.exp(-r2.params['lVC'] / (2 * r2.params['I(lVC ** 2)']))), 0)}
X['q5'] = pd.qcut(X.VC, 5, labels=False); r3 = smf.logit('E15i ~ C(month) + C(year) + C(q5)', X).fit(disp=0, method='bfgs', maxiter=1000)
OUT['logit_VC_besli_OR'] = {f'Q{i + 2}': [round(float(np.exp(r3.params[f'C(q5)[T.{i + 1}]'])), 2), float(f"{r3.pvalues[f'C(q5)[T.{i + 1}]']:.2g}")] for i in range(4)}
OUT['VC_besli_sinirlar'] = [round(float(x), 0) for x in X.VC.quantile([.2, .4, .6, .8])]
OUT['logit_VC_OR_IQR'] = [round(float(np.exp(r.params['lVC'] * iqr)), 3), *[round(float(np.exp(x * iqr)), 3) for x in r.conf_int().loc['lVC']], float(f'{r.pvalues["lVC"]:.2g}')]

fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
axs[0].errorbar(dec.index, dec.p * 100, yerr=[dec.p * 100 - ci[:, 0] * 100, ci[:, 1] * 100 - dec.p * 100], fmt='o-', c='tab:red', capsize=2)
axs[0].set_xticks(dec.index); axs[0].set_xticklabels([f'{v:.0f}' for v in dec.VC], rotation=45, fontsize=7)
axs[0].set_xlabel('Gece havalanma katsayısı desili (medyan, m² s⁻¹)'); axs[0].set_ylabel('Epizot günü olasılığı (%)')
axs[0].set_title('Havalanma katsayısına göre epizot sıklığı', fontsize=9)
for k, c in zip(FORM, ['0.6', 'tab:orange', 'tab:red']):
    fpr, tpr, _ = roc_curve(X.E15i[msk], pred[k][msk]); axs[1].plot(fpr, tpr, c=c, label=f'{k} (AUC {OUT["AUC_yil_bloklu"][k]:.2f})')
axs[1].plot([0, 1], [0, 1], 'k:', lw=.8); axs[1].set_xlabel('Yanlış pozitif oranı'); axs[1].set_ylabel('Doğru pozitif oranı')
axs[1].set_title('Epizot günlerinin ayırt edilmesi (yıl dışarıda ÇD)', fontsize=9); axs[1].legend(frameon=False, fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(f'{H}/fig/14_havalanma_epizot.png'); plt.close()

# ================= D. Katılım =================
M = m.set_index('dt').resample('MS').agg({'Username': ['size', 'nunique']}); M.columns = ['sikayet', 'kullanici']
OUT['katilim_yillik'] = m.groupby(m.dt.dt.year).agg(sikayet=('Username', 'size'), kullanici=('Username', 'nunique')).to_dict('index')
uc = m.Username.value_counts(); OUT['ilk50_pay'] = round(float(uc.iloc[:50].sum() / len(m)), 3); OUT['tek_bildirim_kullanici'] = int((uc == 1).sum())
OUT['gini_kullanici'] = round(float(1 - 2 * np.trapezoid(np.cumsum(np.sort(uc.values)) / uc.sum(), dx=1 / len(uc))), 3)
fig, ax = plt.subplots(figsize=(8, 3)); ax.bar(M.index, M.sikayet, width=25, color='0.6', label='Şikayet')
ax2 = ax.twinx(); ax2.plot(M.index, M.kullanici, 'o-', c='tab:blue', ms=3, label='Aktif kullanıcı'); ax2.spines['top'].set_visible(False)
ax.set_ylabel('Aylık şikayet'); ax2.set_ylabel('Aylık aktif kullanıcı', color='tab:blue'); ax.set_title('Katılım: aylık şikayet ve aktif kullanıcı sayısı')
fig.tight_layout(); fig.savefig(f'{H}/fig/15_katilim.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/ek_analiz.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: v for k, v in OUT.items() if k not in ('VC_desil',)}, ensure_ascii=False, indent=1, default=str))
