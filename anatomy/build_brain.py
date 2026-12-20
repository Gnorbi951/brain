#!/usr/bin/env python3
"""Builds the 3D anatomy for the viewer (copied from prototype/brain-explorer/tools/, which stays frozen): one real person's cortex (FreeSurfer recon-all output of OpenNeuro
ds002785 AOMIC-PIOP1 sub-0001, CC0) with Desikan-Killiany regions, plus deep structures, brainstem
and cerebellum from the Allen Human Reference Atlas (BrainGlobe allen_human_500um v1.0).
Writes brain.json + brain.bin.

usage: build_brain.py <allen_atlas_dir> <subject_dir: lh/rh .pial .sulc .curv .aparc.annot, talairach.xfm> <out_dir>
"""
import json, math, os, struct, sys
from array import array

ATLAS, FSDIR, OUT = sys.argv[1:4]

# ---------- shared geometry helpers ----------
C_AP, C_SI, C_RL = 466 * 250, 378 * 250, 394 * 250
def allen_to3(x, y, z):  # atlas "asr" microns -> X right, Y up, Z posterior, mm
    return [-(z - C_RL) / 1000.0, -(y - C_SI) / 1000.0, (x - C_AP) / 1000.0]

def read_obj(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                a, b, c = line.split()[1:4]
                V.append(allen_to3(float(a), float(b), float(c)))
            elif line.startswith('f '):
                idx = [int(p.split('/')[0]) - 1 for p in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    F.append((idx[0], idx[k], idx[k + 1]))
    return V, F

def decimate(V, F, cell):
    cells, sums, remap = {}, [], {}
    for i in {i for f in F for i in f}:
        x, y, z = V[i]
        k = (math.floor(x / cell), math.floor(y / cell), math.floor(z / cell))
        j = cells.get(k)
        if j is None:
            j = cells[k] = len(sums); sums.append([0.0, 0.0, 0.0, 0])
        s = sums[j]; s[0] += x; s[1] += y; s[2] += z; s[3] += 1
        remap[i] = j
    P = [[s[0] / s[3], s[1] / s[3], s[2] / s[3]] for s in sums]
    out, seen = [], set()
    for a, b, c in F:
        a, b, c = remap[a], remap[b], remap[c]
        key = tuple(sorted((a, b, c)))
        if a == b or b == c or a == c or key in seen:
            continue
        seen.add(key); out.append((a, b, c))
    return P, out

def taubin(P, F, iters=4, lam=0.5, mu=-0.53):
    nb = [set() for _ in P]
    for a, b, c in F:
        nb[a].update((b, c)); nb[b].update((a, c)); nb[c].update((a, b))
    nb = [list(s) for s in nb]
    for _ in range(iters):
        for f in (lam, mu):
            Q = []
            for i, p in enumerate(P):
                n = nb[i]
                if not n:
                    Q.append(p); continue
                inv = 1.0 / len(n)
                Q.append([p[k] + f * (sum(P[j][k] for j in n) * inv - p[k]) for k in range(3)])
            P = Q
    return P

def normals(P, F):
    N = [[0.0, 0.0, 0.0] for _ in P]
    for a, b, c in F:
        ax, ay, az = P[a]; bx, by, bz = P[b]; cx, cy, cz = P[c]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        n = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)  # area-weighted
        for i in (a, b, c):
            N[i][0] += n[0]; N[i][1] += n[1]; N[i][2] += n[2]
    for n in N:
        l = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
        n[0] /= l; n[1] /= l; n[2] /= l
    return N

def centroid(P):
    n = len(P)
    return [sum(p[k] for p in P) / n for k in range(3)]

# ---------- output buffers ----------
fbuf, ibuf, meshes = array('f'), array('I'), []
assert fbuf.itemsize == 4 and ibuf.itemsize == 4
def emit(key, name, group, side, atlas_rgb, natural_rgb, P, T, N=None, S=None):
    assert all(0 <= i < len(P) for t in T for i in t), key
    m = {'key': key, 'name': name, 'group': group, 'side': side, 'atlas': atlas_rgb, 'natural': natural_rgb,
         'nv': len(P), 'pos': len(fbuf)}
    for p in P: fbuf.extend(p)
    if N is not None:
        m['nor'] = len(fbuf)
        for n in N: fbuf.extend(n)
    if S is not None:
        m['shade'] = len(fbuf); fbuf.extend(S)
    m['idx'] = [len(ibuf), len(T) * 3]
    for t in T: ibuf.extend(t)
    meshes.append(m)

# ---------- Allen: deep structures, brainstem, cerebellum ----------
NATURAL = {'grey': [201, 160, 150], 'pale': [222, 204, 194], 'white': [236, 228, 218], 'stem': [230, 214, 202],
           'cereb': [214, 186, 174], 'cortex': [217, 176, 162], 'wall': [233, 224, 212]}
ALLEN = [  # acronym, group, natural tone, split into hemispheres?
    ('Ca', 'deep', 'grey', 1), ('Pu', 'deep', 'grey', 1), ('GPe', 'deep', 'pale', 1), ('GPi', 'deep', 'pale', 1),
    ('NAC', 'deep', 'grey', 1), ('STH', 'deep', 'grey', 1), ('THM', 'deep', 'grey', 1), ('HTH', 'deep', 'grey', 0),
    ('AMY', 'deep', 'grey', 1), ('HiF', 'deep', 'grey', 1), ('MTg', 'brainstem', 'stem', 0), ('MTc', 'brainstem', 'stem', 0),
    ('cpd', 'brainstem', 'white', 1), ('Pn', 'brainstem', 'stem', 0), ('Mo', 'brainstem', 'stem', 0),
]
structs = {s['acronym']: s for s in json.load(open(f'{ATLAS}/structures.json'))}
allen = {}
for acr, group, tone, split in ALLEN:
    s = structs[acr]
    V, F = read_obj(f"{ATLAS}/meshes/{s['id']}.obj")
    parts = {'': F}
    if split:
        parts = {'L': [], 'R': []}
        for f in F:
            parts['R' if (V[f[0]][0] + V[f[1]][0] + V[f[2]][0]) > 0 else 'L'].append(f)
    for side, FF in parts.items():
        P, T = decimate(V, FF, 0.8 if group == 'cerebellum' else 1.5)
        P = taubin(P, T, iters=10 if group == 'cerebellum' else 4)
        allen[acr + ('_' + side if side else '')] = (acr, s['name'], group, side, s['rgb_triplet'], NATURAL[tone], P, T)

# ---------- cerebellum as a solid, from the label volume ----------
# The atlas meshes are a hollow shell of cerebellar cortex; its inner wall shows through where the peduncles
# enter. Fill the white-matter core instead: any voxel with cerebellar cortex on both sides along two or more axes.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allen_volume

def solid_cerebellum():
    CBIDS = {s['id'] for s in structs.values() if structs['CB']['id'] in s['structure_id_path']}
    V, _ = read_obj(f"{ATLAS}/meshes/{structs['CB']['id']}.obj")
    mesh_lo = [min(v[k] for v in V) for k in range(3)]; mesh_hi = [max(v[k] for v in V) for k in range(3)]
    ap, si, rl = [], [], []
    for line in open(f"{ATLAS}/meshes/{structs['CB']['id']}.obj"):
        if line.startswith('v '):
            a, b, c = (float(x) for x in line.split()[1:4]); ap.append(a); si.append(b); rl.append(c)
    lo = [int(min(t) / 500) - 2 for t in (ap, si, rl)]; hi = [int(max(t) / 500) + 3 for t in (ap, si, rl)]
    hi = [lo[k] + (hi[k] - lo[k] + 1) // 2 * 2 for k in range(3)]          # even sizes: 2x2x2 blocks below
    NP, NR, NC = (hi[k] - lo[k] for k in range(3))
    vol = allen_volume.read_box(f'{ATLAS}/annotation.tiff', lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    cb = bytearray(NP * NR * NC)
    for (p, r), row in vol.items():
        base = ((p - lo[0]) * NR + (r - lo[1])) * NC
        for j, lab in enumerate(row):
            if lab in CBIDS: cb[base + j] = 1
    between = bytearray(len(cb))
    def lines():   # every voxel line along each axis: (start index, stride, length)
        for p in range(NP):
            for r in range(NR): yield (p * NR + r) * NC, 1, NC
        for p in range(NP):
            for c in range(NC): yield p * NR * NC + c, NC, NR
        for r in range(NR):
            for c in range(NC): yield r * NC + c, NR * NC, NP
    for start, step, n in lines():
        line = cb[start:start + step * (n - 1) + 1:step]
        f, l = line.find(1), line.rfind(1)
        for i in range(f + 1, l) if f >= 0 else ():
            between[start + i * step] += 1
    solid = bytearray(1 if cb[i] or between[i] >= 2 else 0 for i in range(len(cb)))
    # 1 mm cells (2x2x2 voxels), split at the midline so each half is a closed surface with a flat cut face
    A, B, C = NP // 2, NR // 2, NC // 2
    cells = {'L': bytearray(A * B * C), 'R': bytearray(A * B * C)}
    for a in range(A):
        for b in range(B):
            for c in range(C):
                n = sum(solid[((2 * a + i) * NR + 2 * b + j) * NC + 2 * c + k] for i in (0, 1) for j in (0, 1) for k in (0, 1))
                if n >= 4:
                    x = allen_to3(0, 0, (lo[2] + 2 * c + 0.5) * 500)[0]
                    cells['L' if x < 0 else 'R'][(a * B + b) * C + c] = 1
    out = {}
    for side, cl in cells.items():
        def full(a, b, c): return 0 <= a < A and 0 <= b < B and 0 <= c < C and cl[(a * B + b) * C + c]
        P, vid, T = [], {}, []
        def v(a, b, c):
            k = (a, b, c)
            if k not in vid:
                vid[k] = len(P); P.append(allen_to3((lo[0] + 2 * a - 0.5) * 500, (lo[1] + 2 * b - 0.5) * 500, (lo[2] + 2 * c - 0.5) * 500))
            return vid[k]
        for a in range(A):
            for b in range(B):
                for c in range(C):
                    if not cl[(a * B + b) * C + c]: continue
                    for d, (da, db, dc) in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
                        if full(a + da, b + db, c + dc): continue
                        ax = d // 2; o = [a, b, c]
                        if da + db + dc > 0: o[ax] += 1                    # the face lies on the far side of the cell
                        u = [0, 0, 0]; w = [0, 0, 0]; u[(ax + 1) % 3] = 1; w[(ax + 2) % 3] = 1
                        q = [v(*o), v(o[0] + u[0], o[1] + u[1], o[2] + u[2]),
                             v(o[0] + u[0] + w[0], o[1] + u[1] + w[1], o[2] + u[2] + w[2]), v(o[0] + w[0], o[1] + w[1], o[2] + w[2])]
                        if da + db + dc < 0: q.reverse()                   # (u x w) points along +axis: keep it outward
                        T += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        vol6 = sum(P[a][0] * (P[b][1] * P[c][2] - P[b][2] * P[c][1]) - P[a][1] * (P[b][0] * P[c][2] - P[b][2] * P[c][0])
                   + P[a][2] * (P[b][0] * P[c][1] - P[b][1] * P[c][0]) for a, b, c in T)
        if vol6 < 0: T = [(a, c, b) for a, b, c in T]                      # the atlas axes flip handedness
        out[side] = (taubin(P, T, iters=25), T)
        print(f'cerebellum {side}: {len(P)} verts, {len(T)} triangles, volume {abs(vol6) / 6 / 1000:.0f} cm3')
    new = [p for P, _ in out.values() for p in P]
    print('  bbox new', [round(min(p[k] for p in new)) for k in range(3)], [round(max(p[k] for p in new)) for k in range(3)],
          ' atlas mesh', [round(min(p[k] for p in V)) for k in range(3)], [round(max(p[k] for p in V)) for k in range(3)])
    return out

for side, (P, T) in solid_cerebellum().items():
    allen['CB_' + side] = ('CB', 'cerebellum', 'cerebellum', side, structs['CB']['rgb_triplet'], NATURAL['cereb'], P, T)

# cerebellar folia are drawn by the page's shader: transverse grooves fanning out from near the hilum
cb = [p for k, v in allen.items() if v[2] == 'cerebellum' for p in v[6]]
cbc = centroid(cb); folia = [cbc[1] + 4.0, cbc[2] - 10.0]
for k, (acr, name, group, side, argb, nrgb, P, T) in list(allen.items()):
    emit(k, name, group, side, argb, nrgb, P, T)

# ---------- cortex: one person's FreeSurfer surfaces ----------
LOBE = {}
for g, names in {
    'frontal': 'caudalmiddlefrontal lateralorbitofrontal medialorbitofrontal parsopercularis parsorbitalis parstriangularis '
               'precentral rostralmiddlefrontal superiorfrontal frontalpole paracentral',
    'parietal': 'inferiorparietal postcentral precuneus superiorparietal supramarginal',
    'temporal': 'bankssts entorhinal fusiform inferiortemporal middletemporal parahippocampal superiortemporal temporalpole transversetemporal',
    'occipital': 'cuneus lateraloccipital lingual pericalcarine',
    'limbic': 'caudalanteriorcingulate isthmuscingulate posteriorcingulate rostralanteriorcingulate',
    'insula': 'insula', 'medialwall': 'unknown corpuscallosum'}.items():
    for n in names.split():
        LOBE[n] = g
PRETTY = {
    'bankssts': 'Banks of the superior temporal sulcus', 'caudalanteriorcingulate': 'Anterior cingulate cortex (caudal)',
    'caudalmiddlefrontal': 'Middle frontal gyrus (caudal)', 'cuneus': 'Cuneus', 'entorhinal': 'Entorhinal cortex',
    'fusiform': 'Fusiform gyrus', 'inferiorparietal': 'Inferior parietal lobule', 'inferiortemporal': 'Inferior temporal gyrus',
    'isthmuscingulate': 'Isthmus of the cingulate gyrus', 'lateraloccipital': 'Lateral occipital cortex',
    'lateralorbitofrontal': 'Orbitofrontal cortex (lateral)', 'lingual': 'Lingual gyrus',
    'medialorbitofrontal': 'Orbitofrontal cortex (medial)', 'middletemporal': 'Middle temporal gyrus',
    'parahippocampal': 'Parahippocampal gyrus', 'paracentral': 'Paracentral lobule',
    'parsopercularis': "Inferior frontal gyrus, pars opercularis (Broca's area)", 'parsorbitalis': 'Inferior frontal gyrus, pars orbitalis',
    'parstriangularis': "Inferior frontal gyrus, pars triangularis (Broca's area)", 'pericalcarine': 'Pericalcarine cortex (primary visual cortex, V1)',
    'postcentral': 'Postcentral gyrus (primary somatosensory cortex, S1)', 'posteriorcingulate': 'Posterior cingulate cortex',
    'precentral': 'Precentral gyrus (primary motor cortex, M1)', 'precuneus': 'Precuneus',
    'rostralanteriorcingulate': 'Anterior cingulate cortex (rostral)', 'rostralmiddlefrontal': 'Middle frontal gyrus (rostral)',
    'superiorfrontal': 'Superior frontal gyrus', 'superiorparietal': 'Superior parietal lobule',
    'superiortemporal': 'Superior temporal gyrus', 'supramarginal': 'Supramarginal gyrus', 'frontalpole': 'Frontal pole',
    'temporalpole': 'Temporal pole', 'transversetemporal': "Transverse temporal gyrus (Heschl's, primary auditory cortex)",
    'insula': 'Insula', 'unknown': 'Midline cut surface (corpus callosum, medial wall)', 'corpuscallosum': 'Corpus callosum',
}
LOBE_RGB = {'frontal': [212, 178, 53], 'parietal': [228, 150, 51], 'temporal': [213, 92, 146], 'occipital': [193, 51, 49],
            'limbic': [223, 79, 114], 'insula': [196, 85, 57], 'medialwall': [210, 205, 196]}

# FreeSurfer binary files (big-endian), as written by recon-all
def _be(a):
    if sys.byteorder == 'little': a.byteswap()
    return a

def fs_surf(path):  # -> flat xyz, flat triangle indices, volume geometry from the footer
    b = open(path, 'rb').read()
    assert b[:3] == b'\xff\xff\xfe', path
    o = b.index(b'\n\n', 3) + 2
    nv, nf = struct.unpack('>ii', b[o:o + 8]); o += 8
    v = array('f'); v.frombytes(b[o:o + nv * 12]); o += nv * 12
    f = array('i'); f.frombytes(b[o:o + nf * 12]); o += nf * 12
    geo = {}
    for line in b[o:].decode('latin-1').splitlines():
        k, eq, val = line.partition('=')
        if eq and k.strip() in ('xras', 'yras', 'zras', 'cras'):
            geo[k.strip()] = [float(x) for x in val.split()]
    assert len(geo) == 4, (path, geo)
    return _be(v), _be(f), geo

def fs_curv(path):
    b = open(path, 'rb').read()
    assert b[:3] == b'\xff\xff\xff', path
    nv, _, per = struct.unpack('>iii', b[3:15]); assert per == 1
    a = array('f'); a.frombytes(b[15:15 + nv * 4])
    return _be(a)

def fs_annot(path):  # -> region name per vertex
    b = open(path, 'rb').read(); o = 0
    def i32():
        nonlocal o
        o += 4; return struct.unpack('>i', b[o - 4:o])[0]
    nv = i32()
    pairs = array('i'); pairs.frombytes(b[o:o + nv * 8]); o += nv * 8; _be(pairs)
    assert i32() == 1, 'no colour table'
    assert i32() == -2, 'expected colour table format version 2'
    i32(); n = i32(); o += n                          # max index; name of the original table file
    names = {}
    for _ in range(i32()):
        i32(); n = i32(); name = b[o:o + n].rstrip(b'\0').decode(); o += n
        r, g, bl, _t = i32(), i32(), i32(), i32()
        names[r + (g << 8) + (bl << 16)] = name
    lab = ['unknown'] * nv
    for k in range(0, len(pairs), 2):
        lab[pairs[k]] = names.get(pairs[k + 1], 'unknown')
    return lab

xfm = [float(x) for x in open(f'{FSDIR}/talairach.xfm').read().split('Linear_Transform =')[1].replace(';', ' ').split()[:12]]
XFM = [xfm[0:4], xfm[4:8], xfm[8:12]]               # scanner RAS -> MNI305
M_TK = [[-1, 0, 0], [0, 0, 1], [0, -1, 0]]          # axes of FreeSurfer's conformed volume in surface (tkregister) space
hemis = {}
for h, fs in (('L', 'lh'), ('R', 'rh')):
    pts, tri, geo = fs_surf(f'{FSDIR}/{fs}.pial')
    mdc = [[geo['xras'][r], geo['yras'][r], geo['zras'][r]] for r in range(3)]
    R = [[sum(mdc[r][k] * M_TK[c][k] for k in range(3)) for c in range(3)] for r in range(3)]   # surface -> scanner axes
    A = [[sum(XFM[r][k] * R[k][c] for k in range(3)) for c in range(3)]
         + [sum(XFM[r][k] * geo['cras'][k] for k in range(3)) + XFM[r][3]] for r in range(3)]
    P = []
    for i in range(0, len(pts), 3):
        x, y, z = pts[i], pts[i + 1], pts[i + 2]
        m = [A[r][0] * x + A[r][1] * y + A[r][2] * z + A[r][3] for r in range(3)]   # MNI305 RAS
        P.append([m[0], m[2], -m[1]])                                              # -> X right, Y up, Z posterior
    T = [(tri[i], tri[i + 1], tri[i + 2]) for i in range(0, len(tri), 3)]
    sulc, curv, names = fs_curv(f'{FSDIR}/{fs}.sulc'), fs_curv(f'{FSDIR}/{fs}.curv'), fs_annot(f'{FSDIR}/{fs}.aparc.annot')
    assert len(sulc) == len(curv) == len(P) == len(names), (len(sulc), len(P), len(names))
    hemis[h] = (P, T, sulc, names, curv)
lo = [min(p[k] for H in hemis.values() for p in H[0]) for k in range(3)]
hi = [max(p[k] for H in hemis.values() for p in H[0]) for k in range(3)]
print('cortex in MNI305 (X right, Y up, Z back):', [round(v) for v in lo], [round(v) for v in hi],
      'verts', sum(len(H[0]) for H in hemis.values()), 'regions', sorted({n for H in hemis.values() for n in H[3]}))

# fit the cortex (now in MNI305) onto the Allen frame (MNI152 2009b): match the cerebral bounding box per axis
allen_cortex = []
for acr in ('FP', 'OP', 'SFG', 'TP', 'ITG', 'STG', 'MTG', 'SPL', 'PrCG', 'PoCG', 'LOrG', 'IOG', 'SMG'):
    V, _ = read_obj(f"{ATLAS}/meshes/{structs[acr]['id']}.obj")
    allen_cortex.extend(V[::7])
fs_all = hemis['L'][0] + hemis['R'][0]
lo_a = [min(p[k] for p in allen_cortex) for k in range(3)]; hi_a = [max(p[k] for p in allen_cortex) for k in range(3)]
lo_f = [min(p[k] for p in fs_all) for k in range(3)]; hi_f = [max(p[k] for p in fs_all) for k in range(3)]
scale = [(hi_a[k] - lo_a[k]) / (hi_f[k] - lo_f[k]) for k in range(3)]
for P, *_rest in hemis.values():
    for p in P:
        for k in range(3):
            p[k] = lo_a[k] + (p[k] - lo_f[k]) * scale[k]
print('cortex -> allen scale', [round(s, 3) for s in scale])

def pct(vals, q):
    v = sorted(vals); return v[int(q * (len(v) - 1))]
s_all = [v for h in hemis.values() for v in h[2]]; c_all = [v for h in hemis.values() for v in h[4]]
s_lo, s_hi = pct(s_all, 0.30), pct(s_all, 0.75)          # FreeSurfer sulc/curv: positive = in a sulcus
c_hi, c_lo = pct(c_all, 0.95), pct(c_all, 0.05)
def mottle(p):  # low-frequency colour variation so the tissue doesn't look like plastic
    return 1.0 + 0.035 * (math.sin(p[0] * 0.21 + p[1] * 0.13) + math.sin(p[1] * 0.17 - p[2] * 0.23) + math.sin(p[2] * 0.19 + p[0] * 0.11)) / 3
fs_verts = {}
for h, (P, T, sulc, names, curv) in hemis.items():
    N = normals(P, T)
    shade = []
    for p, sv, cv in zip(P, sulc, curv):
        depth = min(1.0, max(0.0, (sv - s_lo) / (s_hi - s_lo)))
        crease = min(1.0, max(0.0, cv / c_hi)) if cv > 0 else 0.0
        crown = min(1.0, max(0.0, cv / c_lo)) if cv < 0 else 0.0
        shade.append(max(0.16, (1.0 - 0.8 * depth ** 0.6) * (1.0 - 0.3 * crease) * (1.0 + 0.06 * crown) * mottle(p)))
    by = {}
    for t in T:
        a, b, c = names[t[0]], names[t[1]], names[t[2]]
        by.setdefault(b if b == c else a, []).append(t)
    for name, FF in by.items():
        used = sorted({i for t in FF for i in t}); loc = {g: i for i, g in enumerate(used)}
        group = LOBE.get(name, 'medialwall')
        PP = [P[i] for i in used]
        fs_verts[f'{name}_{h}'] = PP
        emit(f'{name}_{h}', PRETTY.get(name, name), group, h, LOBE_RGB[group],
             NATURAL['wall'] if group == 'medialwall' else NATURAL['cortex'],
             PP, [(loc[a], loc[b], loc[c]) for a, b, c in FF], [N[i] for i in used], [shade[i] for i in used])

# ---------- anchors and labels ----------
def cen(*keys): return centroid([p for k in keys for p in (fs_verts.get(k) or allen[k][6])])
thl = allen['THM_L'][6]; zs = [p[2] for p in thl]; z0, z1 = min(zs), max(zs)
lgn = max([p for p in thl if p[2] >= z0 + 0.7 * (z1 - z0)], key=lambda p: -p[0] - p[1])
tc = centroid(thl); lgn = [lgn[k] + 0.25 * (tc[k] - lgn[k]) for k in range(3)]
hth = allen['HTH'][6]; hz = min(p[2] for p in hth)
ch = min([p for p in hth if p[2] <= hz + 3], key=lambda p: p[1]); chiasm = [0.0, ch[1] - 2.0, ch[2] - 3.0]
z_front = min(p[2] for k in ('frontalpole_L', 'frontalpole_R') for p in fs_verts[k])
v1 = cen('pericalcarine_L')
anchors = {'eyeL': [-32.0, chiasm[1] - 6, z_front + 24], 'eyeR': [32.0, chiasm[1] - 6, z_front + 24], 'chiasm': chiasm, 'lgnL': lgn,
           'v1L': v1, 'v2L': cen('lateraloccipital_L'), 'mtL': cen('lateraloccipital_L', 'inferiortemporal_L'),
           'splL': cen('superiorparietal_L'), 'itL': cen('inferiortemporal_L', 'fusiform_L'), 'sc': cen('MTc')}
labels = {}
for g in ('frontal', 'parietal', 'temporal', 'occipital'):
    c = cen(*[m['key'] for m in meshes if m['group'] == g and m['side'] == 'L'])
    labels[g.capitalize() + ' lobe'] = [c[0] - 30, c[1], c[2]]
labels['Cerebellum'] = cen('CB_L', 'CB_R'); labels['Brainstem'] = cen('Pn', 'Mo')
deep = {n: cen(k) for n, k in {'Thalamus': 'THM_L', 'Caudate': 'Ca_L', 'Putamen': 'Pu_L', 'Hippocampus': 'HiF_L',
                                'Amygdala': 'AMY_L', 'Midbrain': 'MTg', 'Pons': 'Pn', 'Medulla': 'Mo'}.items()}

os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/brain.bin', 'wb') as fh:
    fbuf.tofile(fh); ibuf.tofile(fh)
json.dump({'source': 'Cortex: one person (OpenNeuro ds002785 AOMIC-PIOP1 sub-0001, CC0), FreeSurfer pial surface, '
                     'Desikan-Killiany regions. Deep structures, brainstem, '
                     'cerebellum: Allen Human Reference Atlas 3D (Ding et al. 2016) via BrainGlobe.',
           'floats': len(fbuf), 'meshes': meshes, 'folia': folia, 'anchors': anchors, 'labels': labels, 'deepLabels': deep},
          open(f'{OUT}/brain.json', 'w'))
print(f'{len(meshes)} meshes, {len(ibuf)//3} triangles, {os.path.getsize(OUT + "/brain.bin")/1e6:.1f} MB')
print('anchors', {k: [round(x, 1) for x in v] for k, v in anchors.items()})
