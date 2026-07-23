from __future__ import annotations

"""
https://github.com/gajaka/luces-pvs-theories
"""

"""
stosic_v15_2csv.py — 7-node krug (K=7 / prilagodjenje 7/39) — Transport map stability across boots (7/39)

Izvor (Stosić / LUCES):
  luces-pvs-theories-main/transport_stability.pvs
  — T: Bin→Bin (NumBins=7); spearman_rho(T0,T1)>99/100
  — thm_map_persistence, thm_learnability (T_ref≈id)

Mapiranje na 7/39:
  broj → bin: (n-1)*20//39
  CSV u 3 boota; po bootu bin-mapa T_b iz matching A→B (spectral c)
  T_stable(b) = majority T0,T1,T2(b)
  za i∈last: bt=T_stable(bin(i)); skor na brojevima u binu bt (× empirija)
  next = top 7; bez randoma; stop ako uzastopni/AP
"""

from typing import List

import numpy as np
from scipy.stats import spearmanr

from stosic_v1_2csv import CSV_LOTO, CSV_PLUS, EPS, MAX_NUM, load_draws
from stosic_v2_2csv import top7_from_freq
from stosic_v8_2csv import cooccurrence_features, cost_matrix
from stosic_v9_2csv import optimal_matching_support
from stosic_v10_2csv import is_degenerate

NUM_BINS = 7
RHO_MIN = 99 / 100


def num_to_bin(idx0: int) -> int:
    return int(idx0 * NUM_BINS // MAX_NUM)


def bin_numbers(b: int) -> List[int]:
    return [k for k in range(MAX_NUM) if num_to_bin(k) == b]


def boot_bin_map(draws_boot: np.ndarray, C: np.ndarray) -> np.ndarray:
    counts = np.zeros((NUM_BINS, NUM_BINS), dtype=np.float64)
    for t in range(len(draws_boot) - 1):
        src = [int(n) - 1 for n in draws_boot[t]]
        tgt = [int(n) - 1 for n in draws_boot[t + 1]]
        for i, j in optimal_matching_support(src, tgt, C):
            counts[num_to_bin(i), num_to_bin(j)] += 1.0
    T = np.arange(NUM_BINS, dtype=np.int64)  # id fallback (learnable)
    for b in range(NUM_BINS):
        if float(counts[b].sum()) > 0:
            T[b] = int(np.argmax(counts[b]))
    return T


def predict_next(draws: np.ndarray) -> List[int]:
    C = cost_matrix(cooccurrence_features(draws))
    n = len(draws)
    a, b = n // 3, 2 * n // 3
    if a < 2 or b - a < 2 or n - b < 2:
        raise SystemExit("CSV prekratak za 3 boota")
    maps = [boot_bin_map(draws[s:e], C) for s, e in ((0, a), (a, b), (b, n))]
    T_stable = np.zeros(NUM_BINS, dtype=np.int64)
    for bi in range(NUM_BINS):
        votes = [int(m[bi]) for m in maps]
        # majority; tie → manji bin (deterministički)
        best, best_c = 0, -1
        for j in range(NUM_BINS):
            c = votes.count(j)
            if c > best_c or (c == best_c and j < best):
                best, best_c = j, c
        T_stable[bi] = best
    rhos = []
    for u in range(3):
        for v in range(u + 1, 3):
            rho, _ = spearmanr(maps[u].astype(float), maps[v].astype(float))
            rhos.append(float(rho) if rho is not None and not np.isnan(rho) else 0.0)
    nu = np.zeros(MAX_NUM, dtype=np.float64)
    for d in draws:
        for n in d:
            nu[int(n) - 1] += 1.0
    nu = nu / max(nu.sum(), EPS)
    skor = np.zeros(MAX_NUM, dtype=np.float64)
    w = 1.0 + (EPS if all(r > RHO_MIN for r in rhos) else 0.0)
    for n_last in draws[-1]:
        bt = int(T_stable[num_to_bin(int(n_last) - 1)])
        for k in bin_numbers(bt):
            skor[k] += w * (EPS + nu[k])
    combo = top7_from_freq(skor)
    if is_degenerate(combo):
        combo = top7_from_freq(nu)
    return combo


def main():
    next_loto = predict_next(load_draws(CSV_LOTO))
    next_loto_plus = predict_next(load_draws(CSV_PLUS))
    if is_degenerate(next_loto):
        raise SystemExit("degenerisan next_loto (uzastopni/AP) — zaustavljen pre ispisa")
    if is_degenerate(next_loto_plus):
        raise SystemExit("degenerisan next_loto_plus (uzastopni/AP) — zaustavljen pre ispisa")
    print("next_loto:      ", next_loto)
    print("next_loto_plus: ", next_loto_plus)


if __name__ == "__main__":
    main()



"""
next_loto:       [8, 9, 10, 35, 37, 38, 39]
next_loto_plus:  [2, 18, 19, 20, 21, 22, 23]
"""



"""
menjam skor unutar iste teorije (samo persist T0=T1 + Π sa celog CSV).

v15: transport_stability — 20-bin T preko 3 boota, majority persist.
"""



"""
21 teorija

fisher_voronoi → v1, v2
dual_observability → v3
v4 se pozivao na W₂/stabilnost — slabo / nije strogo
entropy_along_geodesic → v5
velocity_asymmetry (+ delom lie_generator_structure) → v6
brenier_uniqueness (+ delom rank_orientation) → v7

kantorovich_duality
cyclical_monotonicity
displacement_interpolation
displacement_concavity
wasserstein_metric (strogo)
transport_structure
transport_structure_v2
transport_stability
stability_of_maps
monge_kantorovich_equivalence
lie_generator_structure (pun T10)
fisher_boundary
hybrid_observability
tangent_bundle
global_optimality
"""



"""
Kratko, o repou:

21 PVS teorija — sve su prošle kroz v1–v22 (neke ranije labavo: naročito v3/v4; rank_orientation je ušao uz Brenier u v7).
Repo je o spektralnom OT / LUCES (ESP32), ne o lotou — 7/39 je naša mapa, ne Stosićev domen.
Najčistije jezgro oko Fisher–Voronoi, Brenier/CM, W₂, T10 (lie_generator_structure). global_optimality je samo aksiomi + lema (bez teorema).
Empirija u PVS-u (bootovi, κ, Monge fraction) ne prenosi se automatski na CSV — samo struktura ideja.
"""
