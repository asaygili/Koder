"""Önceden belirlenmiş tek hipotez: KD koridoru (7 bölge birleşik) — tesis bazında FDR gerektirmeyen birleşik isabet testi.
ERA5 10 m: gün bloklu 999 boş model (yorunge_obs_10m.npz başlangıç noktaları); HYSPLIT: kaydedilmiş gün bloklu boş yörüngeler.
Çıktı: cikti/koridor_testi.json"""
import json, os, numpy as np, pandas as pd
from tesis import tesisler, mask_for, hit
H = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(11)
import revizyon_yorunge as RY   # back(), times (geri_yorunge.py ile aynı kinematik şema)
fac = tesisler()
KOR = ['Velimeşe Organize Sanayi Bölgesi', 'Veliköy Organize Sanayi Bölgesi', 'Yalıboyu Organize Sanayi Bölgesi', 'Kapaklı Organize Sanayi Bölgesi',
       'Çerkezköy Organize Sanayi Bölgesi', 'Çerkezköy Özel Endüstri Bölgesi', 'Çerkezköy Organize Sanayi Bölgesi Endüstriyel Atıksu Arıtma Tesisi']
MK = [mask_for(fac[k]) for k in KOR]
kor = lambda P: np.any([hit(P, mk).any(1) for mk in MK], axis=0)
def ozet(o, n, ep=None):
    r = {'gozlenen': round(float(o.mean()), 4), 'beklenen': round(float(n.mean()), 4), 'oran': round(float(o.mean() / n.mean()), 3),
         'p': round(float((np.sum(n.mean(1) >= o.mean()) + 1) / (len(n) + 1)), 4)}
    if ep is not None:
        oe, ne = o[ep], n[:, ep]; r['epizot'] = {'oran': round(float(oe.mean() / ne.mean()), 3), 'p': round(float((np.sum(ne.mean(1) >= oe.mean()) + 1) / (len(n) + 1)), 4)}
    return r
OUT = {}
for tag in ['10m', '10m_ham', '10m_2021-08-01_2021-09-30']:
    z = np.load(f'{H}/cikti/yorunge_obs_{tag}.npz', allow_pickle=True)
    obs, dt, ep = z['obs'], pd.to_datetime(z['dt']), z['epizot'].astype(bool)
    th0 = ((dt - RY.times[0]) / pd.Timedelta(hours=1)).values; gun = pd.factorize(dt.normalize())[0]; NG = gun.max() + 1
    nl = []
    for _ in range(999):
        ofs = np.where(rng.random(NG) < .5, -1, 1) * rng.integers(1, 31, NG)
        nl.append(kor(RY.back(obs[:, 0, 0].astype(float), obs[:, 0, 1].astype(float), th0 + 24 * ofs[gun])))
    OUT[f'ERA5_{tag}'] = {'n': len(obs), **ozet(kor(obs), np.array(nl), ep)}; print(tag, OUT[f'ERA5_{tag}'], flush=True)
hz = np.load(os.path.join(os.environ.get('HYSPLIT_DIR', r'C:\Users\asayg\HYSPLIT'), 'yorungeler.npz'))
OUT['HYSPLIT'] = {'n': len(hz['obs']), **ozet(kor(hz['obs']), np.array([kor(P) for P in hz['nulls']]))}; print('HYSPLIT', OUT['HYSPLIT'])
json.dump(OUT, open(f'{H}/cikti/koridor_testi.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
