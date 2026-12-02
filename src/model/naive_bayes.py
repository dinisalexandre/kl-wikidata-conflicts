"""
Naive Bayes categórico (só NumPy) + política de decisão por incerteza.

Ideias da UC usadas aqui (PL3):
  - P(Y | f) ∝ P(Y) * prod_i P(f_i | Y)         (Naive Bayes)
  - suavização aditiva / prior de Dirichlet     (alpha)
  - cálculo em log-espaço e normalização        (evita underflow)
  - se 1 - p_max > lambda  ->  QUERY (pedir contexto / revisão humana), senão DECIDE
"""
import csv
import numpy as np

CLASSES = ["same", "new", "conflict", "outdated"]

# Características discretas (ver data/EXTRACTION_FORMAT.md e as regras de anotação).
# As listas definem os valores permitidos; um valor fora da lista dá erro (evita typos).
FEATURES = {
    "property":         ["rector", "students", "qs_ranking"],
    "value_comparison": ["same", "different"],
    "kg_has_current":   ["yes", "no"],
    "kg_has_dates":     ["yes", "no"],
    "duplicate_current": ["yes", "no"],            # ex.: Darmstadt (2 reitores atuais)
    "time_gap":         ["page_not_newer", "newer_le_1y", "newer_gt_1y", "unknown"],
    "text_date_known":  ["yes", "no"],               # a data do valor aparece no texto?
    "evidence_valid":   ["yes", "no", "na"],        # "na" no prompt básico (sem frase)
    "link_reliable":    ["yes", "no"],
}


class CategoricalNaiveBayes:
    def __init__(self, features=FEATURES, classes=CLASSES, alpha=1.0):
        self.features = features
        self.classes = list(classes)
        self.alpha = float(alpha)

    # ---------- codificação ----------
    def _encode(self, rows):
        names = list(self.features)
        X = np.empty((len(rows), len(names)), dtype=int)
        for i, r in enumerate(rows):
            for j, n in enumerate(names):
                v = r[n]
                try:
                    X[i, j] = self.features[n].index(v)
                except ValueError:
                    raise ValueError(f"Valor '{v}' inválido para '{n}'. Permitidos: {self.features[n]}")
        return X

    # ---------- treino: contagens + suavização ----------
    def fit(self, rows, y):
        a = self.alpha
        X = self._encode(rows)
        yi = np.array([self.classes.index(c) for c in y])
        K = len(self.classes)
        cy = np.bincount(yi, minlength=K).astype(float)
        self.log_prior_ = np.log((cy + a) / (cy.sum() + a * K))
        self.log_lik_ = []
        for j, n in enumerate(self.features):
            V = len(self.features[n])
            counts = np.zeros((K, V))
            for k in range(K):
                counts[k] = np.bincount(X[yi == k, j], minlength=V)
            self.log_lik_.append(np.log((counts + a) / (counts.sum(axis=1, keepdims=True) + a * V)))
        return self

    # ---------- inferência em log-espaço ----------
    def predict_log_joint(self, rows):
        X = self._encode(rows)
        lj = np.tile(self.log_prior_, (len(rows), 1))
        for j in range(X.shape[1]):
            lj += self.log_lik_[j][:, X[:, j]].T
        return lj

    def predict_proba(self, rows):
        lj = self.predict_log_joint(rows)
        lj -= lj.max(axis=1, keepdims=True)      # estabilidade numérica
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, rows):
        return [self.classes[k] for k in self.predict_proba(rows).argmax(axis=1)]


# ---------- política de decisão por incerteza (PL3, Parte IV) ----------
def normalized_entropy(proba):
    p = np.clip(proba, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def decide(proba_row, lam):
    """Devolve a ação para um triplo. lam = custo de pedir mais informação."""
    pmax = float(np.max(proba_row))
    return {
        "action": "QUERY" if (1.0 - pmax) > lam else "DECIDE",
        "p_max": pmax,
        "entropy_norm": normalized_entropy(proba_row),
    }


# ---------- validação cruzada agrupada por universidade ----------
def group_kfold_indices(groups, k=5, seed=0):
    """Todos os triplos da mesma universidade ficam no mesmo fold (evita fuga entre prompts)."""
    groups = np.asarray(groups)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    k = min(k, len(ug))
    fold_of = {g: i % k for i, g in enumerate(ug)}
    folds = np.array([fold_of[g] for g in groups])
    for f in range(k):
        test = np.where(folds == f)[0]
        train = np.where(folds != f)[0]
        if len(test) and len(train):
            yield train, test


def cross_val_proba(rows, y, groups, k=5, alpha=1.0, seed=0, features=FEATURES, classes=CLASSES):
    """Probabilidades 'out-of-fold' para todos os triplos."""
    out = np.zeros((len(rows), len(classes)))
    for tr, te in group_kfold_indices(groups, k, seed):
        m = CategoricalNaiveBayes(features, classes, alpha).fit([rows[i] for i in tr], [y[i] for i in tr])
        out[te] = m.predict_proba([rows[i] for i in te])
    return out


# ---------- leitura de um CSV anotado ----------
def load_csv(path, label_col="label", group_col="university_qid", features=FEATURES):
    rows, y, groups = [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({n: r[n] for n in features})
            y.append(r[label_col])
            groups.append(r[group_col])
    return rows, y, groups
