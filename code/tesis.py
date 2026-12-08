"""Ortak: OSM tesisleri ve yörünge-tesis isabet testi (geri_yorunge.py ve hysplit_calistir.py kullanır).
Yörünge dizisi P: (N şikayet, adım, 2) — [..., 0] enlem, [..., 1] boylam; P[:, 0] başlangıç noktası.
"""
import json, os, numpy as np, pandas as pd
from matplotlib.path import Path
H = os.path.dirname(os.path.abspath(__file__))
lat0 = 41.16; kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
BUF, RES = 0.5, 0.002   # 500 m tampon, ~200 m raster

def tesisler():
    els = json.load(open(f'{H}/veri/osm_sanayi.json', encoding='utf-8'))['elements']
    fac = {}
    for el in els:
        t = el.get('tags', {}); ad = t.get('name')
        tur = 'atiksu' if t.get('man_made') == 'wastewater_plant' else 'depolama' if t.get('landuse') == 'landfill' else 'sanayi'
        rings = [el['geometry']] if el['type'] == 'way' else [mb['geometry'] for mb in el.get('members', []) if mb.get('role') == 'outer' and 'geometry' in mb]
        for r in rings:
            xy = np.array([(p['lon'], p['lat']) for p in r])
            if len(xy) >= 3: fac.setdefault(ad or f'adsiz_{len(fac)}', {'tur': tur, 'xy': [], 'adli': bool(ad)})['xy'].append(xy)
    return fac

def _area(xy):
    x, y = (xy[:, 0] - xy[:, 0].mean()) * kx, (xy[:, 1] - xy[:, 1].mean()) * ky
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def secili(fac):  # OSB / serbest bölge / arıtma / çöplük + 0,3 km²'den büyük adlı alanlar
    return {k: f for k, f in fac.items() if f['adli'] and (any(s in k for s in ['Organize', 'OSB', 'Endüstri Bölgesi', 'Serbest Bölge', 'çöplü', 'Çöplü', 'Arıtma'])
                                                           or sum(_area(x) for x in f['xy']) > 0.3)}

def mask_for(f):
    V_ = np.vstack(f['xy']); x0, x1 = V_[:, 0].min() - .01, V_[:, 0].max() + .01; y0, y1 = V_[:, 1].min() - .01, V_[:, 1].max() + .01
    xs, ys = np.arange(x0, x1, RES), np.arange(y0, y1, RES); X, Y = np.meshgrid(xs, ys); pts = np.c_[X.ravel(), Y.ravel()]
    M = np.zeros(len(pts), bool)
    for xy in f['xy']:
        M |= Path(xy).contains_points(pts)
        d = np.full(len(pts), np.inf)
        for a_, b_ in zip(xy[:-1], xy[1:]):   # kenarlara uzaklık (km)
            ab = (b_ - a_) * [kx, ky]; ap = (pts - a_) * [kx, ky]
            tt = np.clip((ap @ ab) / max(ab @ ab, 1e-9), 0, 1); d = np.minimum(d, np.hypot(*(ap - tt[:, None] * ab).T))
        M |= d <= BUF
    return x0, y0, M.reshape(X.shape)

def hit(P, mk):
    x0, y0, M = mk
    jj = np.floor((P[..., 1] - x0) / RES).astype(int); ii = np.floor((P[..., 0] - y0) / RES).astype(int)
    inb = (ii >= 0) & (ii < M.shape[0]) & (jj >= 0) & (jj < M.shape[1])
    h = np.zeros(ii.shape, bool); h[inb] = M[ii[inb], jj[inb]]
    return h

def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out

def tesis_testi(obs, nulls, ep, dt_saat, fac=None):
    """obs: gözlenen yörüngeler; nulls: boş model yörüngeleri listesi; ep: epizot maskesi; dt_saat: adım (saat)."""
    fac = fac or tesisler(); rows = []; NREP = len(nulls)
    for k, f in secili(fac).items():
        mk = mask_for(f)
        start_in = hit(obs[:, :1, :], mk)[:, 0]          # tesis içinden/yanından yapılan şikayetler dışlanır
        ho = hit(obs, mk); any_o = ho.any(1) & ~start_in
        hn = np.array([(hit(P, mk).any(1) & ~start_in) for P in nulls])
        po, pn = any_o.mean(), hn.mean(1); poe, pne = any_o[ep].mean(), hn[:, ep].mean(1)
        first = np.argmax(ho, 1)[any_o] * dt_saat; V_ = np.vstack(f['xy'])
        rows.append({'ad': k, 'tur': f['tur'], 'uzaklik_km': round(float(np.hypot((V_[:, 0].mean() - 27.822) * kx, (V_[:, 1].mean() - 41.155) * ky)), 1),
                     'isabet_gozlenen': round(po, 4), 'isabet_beklenen': round(pn.mean(), 4), 'oran': round(po / max(pn.mean(), 1e-9), 3),
                     'p': round((np.sum(pn >= po) + 1) / (NREP + 1), 3),
                     'oran_epizot': round(poe / max(pne.mean(), 1e-9), 3), 'p_epizot': round((np.sum(pne >= poe) + 1) / (NREP + 1), 3),
                     'medyan_varis_saat': round(float(np.median(first)), 2) if len(first) else np.nan})
    T = pd.DataFrame(rows); T['q'] = bh(T.p).round(3); T['q_epizot'] = bh(T.p_epizot).round(3)
    return T.sort_values('oran', ascending=False), fac

def tesis_testi_akis(obs, nuller, ep, dt_saat, fac=None, yogunluk=None):
    """tesis_testi'nin bellek dostu sürümü: nuller bir üreteçtir (her tekrar bir yörünge dizisi), yalnız isabet vektörleri tutulur.
    yogunluk: verilirse her boş tekrar için yogunluk(P) toplanır; ortalaması döndürülür."""
    fac = fac or tesisler(); S = secili(fac)
    mks = {k: mask_for(f) for k, f in S.items()}
    st = {k: hit(obs[:, :1, :], mk)[:, 0] for k, mk in mks.items()}
    hn = {k: [] for k in S}; dsum = 0; n = 0
    for P in nuller:
        for k, mk in mks.items(): hn[k].append(hit(P, mk).any(1) & ~st[k])
        if yogunluk is not None: dsum = dsum + yogunluk(P)
        n += 1
    rows = []
    for k, f in S.items():
        ho = hit(obs, mks[k]); any_o = ho.any(1) & ~st[k]; H_ = np.array(hn[k])
        po, pn = any_o.mean(), H_.mean(1); poe, pne = any_o[ep].mean(), H_[:, ep].mean(1)
        first = np.argmax(ho, 1)[any_o] * dt_saat; V_ = np.vstack(f['xy'])
        rows.append({'ad': k, 'tur': f['tur'], 'uzaklik_km': round(float(np.hypot((V_[:, 0].mean() - 27.822) * kx, (V_[:, 1].mean() - 41.155) * ky)), 1),
                     'isabet_gozlenen': round(po, 4), 'isabet_beklenen': round(pn.mean(), 4), 'oran': round(po / max(pn.mean(), 1e-9), 3),
                     'p': round((np.sum(pn >= po) + 1) / (n + 1), 4),
                     'oran_epizot': round(poe / max(pne.mean(), 1e-9), 3), 'p_epizot': round((np.sum(pne >= poe) + 1) / (n + 1), 4),
                     'medyan_varis_saat': round(float(np.median(first)), 2) if len(first) else np.nan})
    T = pd.DataFrame(rows); T['q'] = bh(T.p).round(4); T['q_epizot'] = bh(T.p_epizot).round(4)
    return T.sort_values('oran', ascending=False), fac, (dsum / n if yogunluk is not None else None)
