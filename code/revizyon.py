"""Hakem revizyonu — ek analizler.
A. Meteoroloji ve saat terimleri: ML-NB2 olabilirlik oranı testleri, kümelenmiş Wald testleri, hafta bloklu çapraz doğrulama
B. Koku tanımı–koridor ilişkisi: mevsim/saat/epizot/yıl/kullanıcı kontrollü modeller ve gün bloklu kaydırılmış yörüngelerle plasebo
C. Epizot ayrımı: yıl dışarıda / ileriye dönük (zamana dayalı) doğrulama, hafta bloklu bootstrap ile AUC güven aralıkları ve farkları
D. PSCF ve CWT (Çorlu merkezli saatlik geri yörüngeler) ve bölge düzeyinde isabet oranıyla karşılaştırma (fig/18_PSCF_CWT.png)
Çalıştırma: python -X utf8 revizyon.py   (İngilizce şekil: python -X utf8 fig_en.py revizyon.py)
Çıktı: cikti/revizyon.json
"""
import json, os, numpy as np, pandas as pd, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score
from tesis import tesisler, secili, mask_for, hit, kx, ky
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); OUT = {}
EN = getattr(plt.Figure.savefig, '__name__', '') == 'save'
T_ = (lambda en, tr: en) if EN else (lambda en, tr: tr)
rng = np.random.default_rng(2026)

# ---------------- ortak veri (analiz.py ile aynı) ----------------
m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)
def fix(v, lo, hi):
    v = pd.to_numeric(v, errors='coerce').astype(float).values
    for k in range(1, 8):
        w = v / 10**k; v = np.where((v > hi) & (w >= lo) & (w <= hi), w, v)
    return v
m['lat'], m['lon'] = fix(m.Latitude, 40.9, 41.4), fix(m.Longitude, 27.4, 28.2)
m['olcekli'] = (m.lat != pd.to_numeric(m.Latitude, errors='coerce')) | (m.lon != pd.to_numeric(m.Longitude, errors='coerce'))
OUT['n_olcekli_koordinat'] = int(m.olcekli.sum())
e = json.load(open(f'{H}/era5_corlu.json', encoding='utf-8'))['hourly']
w = pd.DataFrame(e); w['t'] = pd.to_datetime(w.pop('time')); w = w.set_index('t'); w.columns = ['T', 'RH', 'WS', 'WD', 'P', 'BLH', 'PR', 'CC']
w = w.loc[m.dt.min().floor('D'):m.dt.max().ceil('D')]
d = w.join(m.set_index('dt').resample('h').size().reindex(w.index, fill_value=0).rename('n'))
for c in ['T', 'RH', 'WS', 'BLH']: d[c + '3'] = d[c].rolling(3, min_periods=1).mean()
u, v = -d.WS * np.sin(np.radians(d.WD)), -d.WS * np.cos(np.radians(d.WD))
d['WD3'] = (np.degrees(np.arctan2(-u.rolling(3, 1).mean(), -v.rolling(3, 1).mean())) + 360) % 360
d['hour'], d['dow'], d['month'], d['year'] = d.index.hour, d.index.dayofweek, d.index.month, d.index.year
d['lBLH3'] = np.log(d.BLH3.clip(lower=10)); d['sWD'], d['cWD'] = np.sin(np.radians(d.WD3)), np.cos(np.radians(d.WD3))
for k in (1, 2): d[f's{k}'], d[f'c{k}'] = np.sin(2 * np.pi * k * d.hour / 24), np.cos(2 * np.pi * k * d.hour / 24)
dd = d.dropna(subset=['lBLH3', 'WS3', 'T3', 'RH3']).copy()
MET, HAR = ['lBLH3', 'WS3', 'T3', 'RH3', 'sWD', 'cWD'], ['s1', 'c1', 's2', 'c2']
FB = 'n ~ C(dow) + C(month) + C(year)'
FM = {'takvim+saat': FB + ' + ' + ' + '.join(HAR), 'takvim+meteo': FB + ' + ' + ' + '.join(MET), 'tam': FB + ' + ' + ' + '.join(MET + HAR)}

# ================= A. Model karşılaştırması =================
A = {}
# 1) dispersiyon serbest (ML) NB2; iç içe modeller için olabilirlik oranı testleri
ml = {k: smf.negativebinomial(f, dd).fit(disp=0, method='bfgs', maxiter=2000) for k, f in FM.items()}
A['ML_alpha'] = {k: round(float(r.params['alpha']), 3) for k, r in ml.items()}
A['ML_AIC'] = {k: round(float(r.aic), 1) for k, r in ml.items()}
for a_, b_, df in [('takvim+saat', 'tam', len(MET)), ('takvim+meteo', 'tam', len(HAR))]:
    lr = 2 * (ml[b_].llf - ml[a_].llf); A[f'LRT_{a_}_vs_tam'] = {'LR': round(float(lr), 1), 'df': df, 'p': float(f'{stats.chi2.sf(lr, df):.2g}')}
# 2) bağımlılığa dayanıklı birleşik Wald testleri (gün ve hafta kümelenmiş SE), sabit alpha'lı GLM
al = float(ml['tam'].params['alpha']); hafta = (dd.index.normalize() - pd.to_timedelta(dd.index.dayofweek, 'D')).factorize()[0]
for ad_, g in [('gun', dd.index.normalize().factorize()[0]), ('hafta', hafta)]:
    r = smf.glm(FM['tam'], dd, family=sm.families.NegativeBinomial(alpha=al)).fit(cov_type='cluster', cov_kwds={'groups': g})
    for blk, terms in [('meteo', MET), ('saat_harmonik', HAR)]:
        wt = r.wald_test(', '.join(f'{t} = 0' for t in terms), scalar=True)
        A[f'Wald_{blk}_{ad_}_kume'] = {'chi2': round(float(wt.statistic), 1), 'df': len(terms), 'p': float(f'{wt.pvalue:.2g}')}
# 3) hafta bloklu 10 katlı çapraz doğrulama: dışarıda bırakılan haftalarda NB2 log-olabilirlik
wk = pd.Series(hafta, dd.index); kat = rng.integers(0, 10, wk.max() + 1)[wk.values]
ll = {k: np.zeros(10) for k in FM}
def nb_ll(y, mu, a): n_ = 1 / a; return stats.nbinom.logpmf(y, n_, n_ / (n_ + mu)).sum()
for f_ in range(10):
    tr, te = dd[kat != f_], dd[kat == f_]
    for k, f in FM.items():
        po = smf.glm(f, tr, family=sm.families.Poisson()).fit(); mu = po.mu
        a = max(float(sm.OLS(((tr.n.values - mu) ** 2 - tr.n.values) / mu, mu).fit().params[0]), 1e-3)
        r = smf.glm(f, tr, family=sm.families.NegativeBinomial(alpha=a)).fit()
        ll[k][f_] = nb_ll(te.n.values, r.predict(te).values, a)
A['CV_hafta_bloklu_LL'] = {k: round(float(v.sum()), 1) for k, v in ll.items()}
for a_, b_ in [('takvim+saat', 'takvim+meteo'), ('takvim+saat', 'tam'), ('takvim+meteo', 'tam')]:
    dif = ll[b_] - ll[a_]
    A[f'CV_fark_{b_}_eksi_{a_}'] = {'toplam': round(float(dif.sum()), 1), 'kat_ort': round(float(dif.mean()), 1), 'kat_SE': round(float(dif.std(ddof=1) / np.sqrt(10)), 1),
                                    'olumlu_kat': int((dif > 0).sum()), 'p_isaret': float(f'{stats.binomtest(int((dif > 0).sum()), 10).pvalue:.2g}'),
                                    'p_t': float(f'{stats.ttest_1samp(dif, 0).pvalue:.2g}')}
OUT['A_model_karsilastirma'] = A; print('A', json.dumps(A, ensure_ascii=False))

# ---------------- yörünge araçları (geri_yorunge.py ile aynı) ----------------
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

# ================= B. Koku tanımı ve koridor: karıştırıcı kontrolü ve plasebo =================
GRP_KIM = ['Kimyasal', 'Plastik', 'Gaz', 'Yağ-Petrokimyasal-Akaryakıt benzeri', 'Asfalt-Lastik', 'Yakıt', 'Yağ', 'Oje-aseton benzeri koku', 'Yapıştırıcı kokusu', 'Boya', 'Klor']
D = pd.read_csv(f'{H}/cikti/gunluk_seri.csv', index_col=0, parse_dates=True)
b = m[m.lat.between(41.05, 41.30) & m.lon.between(27.60, 28.05)].copy()
b['epizot'] = b.dt.dt.normalize().isin(D.index[D.E15]).astype(int)
th0 = ((b.dt - times[0]) / pd.Timedelta(hours=1)).values; ok = (th0 > 6) & (th0 < len(times) - 1); b, th0 = b[ok].reset_index(drop=True), th0[ok]
fac = tesisler()
KOR = ['Velimeşe Organize Sanayi Bölgesi', 'Veliköy Organize Sanayi Bölgesi', 'Yalıboyu Organize Sanayi Bölgesi', 'Kapaklı Organize Sanayi Bölgesi',
       'Çerkezköy Organize Sanayi Bölgesi', 'Çerkezköy Özel Endüstri Bölgesi', 'Çerkezköy Organize Sanayi Bölgesi Endüstriyel Atıksu Arıtma Tesisi']
MK = [mask_for(fac[k]) for k in KOR]
def koridor(P): return np.any([hit(P, mk).any(1) for mk in MK], axis=0)
b['kor'] = koridor(back(b.lat.values, b.lon.values, th0)).astype(float)
b['kim'] = b['Odour Type'].isin(GRP_KIM).astype(float); b['siddet'] = pd.to_numeric(b['Odour Intensity'], errors='coerce')
b['saat3'] = b.dt.dt.hour // 3; b['ay'] = b.dt.dt.month; b['yil'] = b.dt.dt.year
bb = b[b.groupby('Username').Username.transform('size') >= 2].dropna(subset=['siddet']).copy()
cl = {'cov_type': 'cluster', 'cov_kwds': {'groups': pd.factorize(bb.Username)[0]}}
B = {'n': len(bb), 'koridor_payi': round(float(b.kor.mean()), 3)}
specs = {'ham': 'kim ~ kor', 'kontrollu': 'kim ~ kor + C(ay) + C(saat3) + epizot + C(yil)', 'kontrollu_kullanici_FE': 'kim ~ kor + C(ay) + C(saat3) + epizot + C(yil) + C(Username)'}
for k, f in specs.items():
    r = smf.ols(f, bb).fit(**cl); B[f'kimyasal_{k}_yp'] = [round(float(r.params['kor'] * 100), 1), *[round(float(x * 100), 1) for x in r.conf_int().loc['kor']], float(f"{r.pvalues['kor']:.2g}")]
r = smf.ols(specs['kontrollu_kullanici_FE'].replace('kim ~', 'siddet ~'), bb).fit(**cl)
B['siddet_kontrollu_kullanici_FE'] = [round(float(r.params['kor']), 3), *[round(float(x), 3) for x in r.conf_int().loc['kor']], float(f"{r.pvalues['kor']:.2g}")]
# plasebo: aynı konum/saat, gün bloklu kaydırılmış meteoroloji ile koridor sınıflaması — hava kütlesi değil konum/zaman karıştırıcısıysa ilişki sürer
gun = pd.factorize(b.dt.dt.normalize())[0]; NG = gun.max() + 1; Xc = None; pl = []
yv = bb.kim.values; Z = pd.get_dummies(bb[['ay', 'saat3', 'yil', 'Username']].astype(str), drop_first=True).astype(float).values
Z = np.c_[np.ones(len(bb)), bb.epizot.values, Z]; Q, _ = np.linalg.qr(Z); res_y = yv - Q @ (Q.T @ yv)
idx = bb.index.values
for _ in range(199):
    ofs = np.where(rng.random(NG) < .5, -1, 1) * rng.integers(1, 31, NG)
    kp = koridor(back(b.lat.values, b.lon.values, th0 + 24 * ofs[gun])).astype(float)[idx]
    rx = kp - Q @ (Q.T @ kp); pl.append(float(rx @ res_y / (rx @ rx)) * 100)
pl = np.array(pl); B['plasebo_kimyasal_yp'] = {'ort': round(float(pl.mean()), 1), 'yuzde2_5_97_5': [round(float(x), 1) for x in np.percentile(pl, [2.5, 97.5])],
                                                'p_gozlenen_ustu': round(float((np.sum(pl >= B['kimyasal_kontrollu_kullanici_FE_yp'][0]) + 1) / (len(pl) + 1)), 3)}
OUT['B_koku_koridor'] = B; print('B', json.dumps(B, ensure_ascii=False))

# ================= C. Epizot ayrımı: zamana dayalı doğrulama ve AUC güven aralıkları =================
ng = w[(w.index.hour >= 21) | (w.index.hour < 6)].copy(); ng['VC'] = ng.BLH * ng.WS; ng['gun'] = (ng.index - pd.Timedelta(hours=12)).normalize()
N = ng.groupby('gun').agg(VC=('VC', 'mean'), RH=('RH', 'mean')); N['Tmax'] = w['T'].resample('D').max()
X = D[['n', 'E15']].join(N, how='inner').dropna(); X = X[X.index <= D.index.max()]
X['lVC'] = np.log(X.VC); X['month'] = X.index.month; X['year'] = X.index.year; X['E15i'] = X.E15.astype(int)
FORM = {'Takvim': 'E15i ~ C(month)', 'Takvim + VC': 'E15i ~ C(month) + lVC', 'Takvim + meteoroloji': 'E15i ~ C(month) + lVC + RH + Tmax'}
def tahmin(egit, test):
    p = {k: pd.Series(np.nan, X.index) for k in FORM}
    for tr_m, te_m in zip(egit, test):
        for k, f in FORM.items(): p[k][te_m] = smf.logit(f, X[tr_m]).fit(disp=0, method='bfgs', maxiter=1000).predict(X[te_m]).values
    return p
yrs = sorted(X.year.unique())
LOYO = tahmin([X.year != y for y in yrs], [X.year == y for y in yrs])
ILERI = tahmin([X.year < y for y in yrs if y >= 2022], [X.year == y for y in yrs if y >= 2022])
hf = (X.index - pd.to_timedelta(X.index.dayofweek, 'D')).factorize()[0]
C = {}
for ad_, P in [('yil_disarida', LOYO), ('ileriye_donuk_2022_2025', ILERI)]:
    ms = P['Takvim'].notna().values; y = X.E15i.values[ms]; pr = {k: v.values[ms] for k, v in P.items()}; hw = pd.factorize(hf[ms])[0]
    auc = {k: roc_auc_score(y, p) for k, p in pr.items()}
    bs = {k: [] for k in pr}; nw_ = hw.max() + 1; grp_i = [np.where(hw == i)[0] for i in range(nw_)]
    for _ in range(2000):   # hafta bloklu bootstrap (ardışık günlerin bağımlılığı korunur)
        ii = np.concatenate([grp_i[i] for i in rng.integers(0, nw_, nw_)])
        if y[ii].min() == y[ii].max(): continue
        for k in pr: bs[k].append(roc_auc_score(y[ii], pr[k][ii]))
    bs = {k: np.array(v) for k, v in bs.items()}
    C[ad_] = {'n_gun': int(ms.sum()), 'n_epizot': int(y.sum()),
              'AUC': {k: [round(float(auc[k]), 3), *[round(float(x), 3) for x in np.percentile(bs[k], [2.5, 97.5])]] for k in pr},
              'fark_VC_eksi_takvim': [round(float(auc['Takvim + VC'] - auc['Takvim']), 3), *[round(float(x), 3) for x in np.percentile(bs['Takvim + VC'] - bs['Takvim'], [2.5, 97.5])]],
              'fark_meteo_eksi_takvim': [round(float(auc['Takvim + meteoroloji'] - auc['Takvim']), 3), *[round(float(x), 3) for x in np.percentile(bs['Takvim + meteoroloji'] - bs['Takvim'], [2.5, 97.5])]]}
OUT['C_epizot_AUC'] = C; print('C', json.dumps(C, ensure_ascii=False))
# yükselen kol: beşli dilimler (ek_analiz.py ile aynı model) — yorum için
X['q5'] = pd.qcut(X.VC, 5, labels=False); r3 = smf.logit('E15i ~ C(month) + C(year) + C(q5)', X).fit(disp=0, method='bfgs', maxiter=1000)
OUT['C_besli_OR'] = {f'Q{i + 2}': [round(float(np.exp(r3.params[f'C(q5)[T.{i + 1}]'])), 2), *[round(float(np.exp(x)), 2) for x in r3.conf_int().loc[f'C(q5)[T.{i + 1}]']],
                                   float(f"{r3.pvalues[f'C(q5)[T.{i + 1}]']:.2g}")] for i in range(4)}

# ================= D. PSCF ve CWT =================
C0 = (41.155, 27.822)
hh = d[(d.index >= times[0] + pd.Timedelta(hours=7)) & (d.index <= times[-1])]
thh = ((hh.index - times[0]) / pd.Timedelta(hours=1)).values.astype(float)
P = back(np.full(len(hh), C0[0]), np.full(len(hh), C0[1]), thh)
gx, gy = np.arange(27.45, 28.31, 0.02), np.arange(40.98, 41.43, 0.015)
lat_e, lon_e = P[:, 1:, 0], P[:, 1:, 1]; cnt = hh.n.values
def h2(wt=None): return np.histogram2d(lat_e.ravel(), lon_e.ravel(), bins=[gy, gx], weights=None if wt is None else np.repeat(wt, lat_e.shape[1]))[0]
nij = h2(); mij = h2((cnt >= 1).astype(float)); cwt_num = h2(cnt.astype(float))
avg = nij[nij > 0].mean()
Wf = np.where(nij > 3 * avg, 1, np.where(nij > 1.5 * avg, .7, np.where(nij > avg, .42, .17)))   # Polissar ağırlığı
PSCF = np.where(nij > 0, mij / np.maximum(nij, 1), np.nan) * Wf; CWT = np.where(nij > 0, cwt_num / np.maximum(nij, 1), np.nan) * Wf
PSCF[nij < 5], CWT[nij < 5] = np.nan, np.nan
D_ = {'n_saat': len(hh), 'PSCF_olcut': 'saatte ≥1 şikayet', 'kriter_payi': round(float((cnt >= 1).mean()), 3), 'hucre_derece': [0.015, 0.02]}
tt = pd.read_csv(f'{H}/cikti/yorunge_tesis_testi_10m.csv'); S = secili(fac); rows = []
cy, cxx = (gy[:-1] + gy[1:]) / 2, (gx[:-1] + gx[1:]) / 2; CY, CX = np.meshgrid(cy, cxx, indexing='ij')
for k, f in S.items():
    x0, y0, M = mask_for(f); jj = np.floor((CX - x0) / .002).astype(int); ii = np.floor((CY - y0) / .002).astype(int)
    inb = (ii >= 0) & (ii < M.shape[0]) & (jj >= 0) & (jj < M.shape[1]); sel = np.zeros(CX.shape, bool); sel[inb] = M[ii[inb], jj[inb]]
    if not sel.any():   # hücre merkezine düşmeyen küçük poligon: en yakın hücre
        Vv = np.vstack(f['xy']); sel[np.argmin(abs(cy - Vv[:, 1].mean())), np.argmin(abs(cxx - Vv[:, 0].mean()))] = True
    rows.append({'ad': k, 'PSCF': np.nanmean(PSCF[sel]), 'CWT': np.nanmean(CWT[sel])})
Z_ = pd.DataFrame(rows).merge(tt[['ad', 'oran', 'q', 'uzaklik_km']], on='ad')
Z_['PSCF_oran'] = Z_.PSCF / np.nanmean(PSCF); Z_['CWT_oran'] = Z_.CWT / np.nanmean(CWT)
D_['spearman_isabet_PSCF'] = round(float(stats.spearmanr(Z_.oran, Z_.PSCF, nan_policy='omit')[0]), 2)
D_['spearman_isabet_CWT'] = round(float(stats.spearmanr(Z_.oran, Z_.CWT, nan_policy='omit')[0]), 2)
anl = Z_.q < .05; D_['PSCF_oran_anlamli_bolgeler_medyan'] = round(float(Z_.PSCF_oran[anl].median()), 2); D_['PSCF_oran_diger_medyan'] = round(float(Z_.PSCF_oran[~anl].median()), 2)
D_['CWT_oran_anlamli_bolgeler_medyan'] = round(float(Z_.CWT_oran[anl].median()), 2); D_['CWT_oran_diger_medyan'] = round(float(Z_.CWT_oran[~anl].median()), 2)
D_['bolgeler'] = Z_.round(3).sort_values('PSCF', ascending=False).to_dict('records')
OUT['D_PSCF_CWT'] = D_; print('D', {k: v for k, v in D_.items() if k != 'bolgeler'})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
col = {'sanayi': 'k', 'atiksu': 'tab:green', 'depolama': 'tab:purple'}
for ax, Zm, lab, cm in [(axs[0], PSCF, T_('(a) Weighted PSCF (hours with ≥1 complaint)', '(a) Ağırlıklı PSCF (≥1 şikayetli saatler)'), 'YlOrRd'),
                        (axs[1], CWT, T_('(b) Weighted CWT (complaints per hour)', '(b) Ağırlıklı CWT (saatlik şikayet)'), 'YlGnBu')]:
    pc = ax.pcolormesh(gx, gy, Zm, cmap=cm, shading='flat')
    for f in fac.values():
        for xy in f['xy']: ax.fill(xy[:, 0], xy[:, 1], fc='none', ec=col[f['tur']], lw=.5)
    ax.plot(C0[1], C0[0], 'k*', ms=10); ax.set_aspect(1 / np.cos(np.radians(41.16))); ax.set_xlim(gx[0], gx[-1]); ax.set_ylim(gy[0], gy[-1])
    ax.set_title(lab, fontsize=9); fig.colorbar(pc, ax=ax, shrink=.75)
fig.text(.01, .01, T_('6-h ERA5 10 m back-trajectories from Çorlu for every hour, Oct 2020 – Oct 2025. Polygons: © OpenStreetMap contributors (ODbL).',
                      'Çorlu’dan her saat için 6 sa ERA5 10 m geri yörüngeleri, Ekim 2020 – Ekim 2025. Poligonlar: © OpenStreetMap katkıcıları (ODbL).'), fontsize=6.5)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(f'{H}/fig/18_PSCF_CWT.png', dpi=int(os.environ.get('FIG_DPI', 200))); plt.close()
json.dump(OUT, open(f'{H}/cikti/revizyon.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
