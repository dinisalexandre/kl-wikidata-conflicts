"""
DEMO COM DADOS SINTÉTICOS – só serve para verificar que o código funciona.
Os números NÃO são resultados do projeto. Corre: python demo_synthetic.py
"""
import numpy as np
from naive_bayes import CLASSES, FEATURES, cross_val_proba
from metrics import to_index, per_class_prf, macro_f1, brier, ece, lambda_sweep

rng = np.random.default_rng(42)
K = len(CLASSES)
prior = np.array([0.55, 0.15, 0.10, 0.20])

# Para cada classe e característica, uma distribuição aleatória (Dirichlet) – "mundo sintético"
dists = {c: {n: rng.dirichlet(np.ones(len(v)) * 0.8) for n, v in FEATURES.items()} for c in range(K)}

rows, y, groups = [], [], []
for uni in range(26):
    for _ in range(6):                       # 26 universidades x 6 triplos ~ 156
        k = rng.choice(K, p=prior)
        r = {n: FEATURES[n][rng.choice(len(FEATURES[n]), p=dists[k][n])] for n in FEATURES}
        rows.append(r); y.append(CLASSES[k]); groups.append(f"U{uni:02d}")

proba = cross_val_proba(rows, y, groups, k=5, alpha=1.0, seed=0)
yt = to_index(y, CLASSES)
yp = proba.argmax(axis=1)

print(f"n = {len(y)} triplos (sintéticos)")
print(f"exatidão       : {(yp == yt).mean():.3f}   (maioria sempre: {np.bincount(yt).max() / len(yt):.3f})")
print(f"F1 macro       : {macro_f1(yt, yp, K):.3f}")
print(f"Brier / ECE    : {brier(proba, yt):.3f} / {ece(proba, yt):.3f}")
print("\nPor classe:")
for c, r in zip(CLASSES, per_class_prf(yt, yp, K)):
    print(f"  {c:9s} P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1']:.2f} n={r['support']}")
print("\nVarrimento de lambda (QUERY quando 1 - p_max > lambda):")
for r in lambda_sweep(proba, yt, [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]):
    print(f"  lambda={r['lambda']:.2f}  cobertura={r['coverage']:.2f}  exatidão(decididos)={r['acc_decided']:.2f}  consultas={r['n_query']}")
