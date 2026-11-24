"""
data.py - Load and preprocess the NSL-KDD dataset.

Steps (same for every model, so the comparison is fair):
  1. Read KDDTrain+, KDDTest+ and KDDTest-21.
  2. Label: 0 = normal, 1 = attack. Also keep the attack category (DoS, Probe, R2L, U2R).
  3. One-hot encode the 3 text columns (protocol_type, service, flag).
  4. log(1+x) on the numeric columns (byte counts are very skewed), then standardise
     using statistics of NORMAL training traffic only.
  5. PCA down to k components (k = number of qubits), fitted on NORMAL training traffic.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]

# Standard NSL-KDD attack -> category mapping (includes attacks that only appear in the test set)
ATTACK_CATEGORY = {}
for a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2", "mailbomb",
          "processtable", "udpstorm", "worm"]:
    ATTACK_CATEGORY[a] = "DoS"
for a in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]:
    ATTACK_CATEGORY[a] = "Probe"
for a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy", "warezclient",
          "warezmaster", "named", "sendmail", "snmpgetattack", "snmpguess", "xlock", "xsnoop"]:
    ATTACK_CATEGORY[a] = "R2L"
for a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack", "xterm",
          "httptunnel"]:
    ATTACK_CATEGORY[a] = "U2R"


def load_raw(name):
    df = pd.read_csv(os.path.join(DATA_DIR, name), header=None, names=COLUMNS)
    df = df.drop(columns=["num_outbound_cmds"])          # constant zero column
    df["y"] = (df["label"] != "normal").astype(int)
    df["category"] = df["label"].map(lambda l: "Normal" if l == "normal"
                                     else ATTACK_CATEGORY.get(l, "Other"))
    return df


class Preprocessor:
    """Fitted on normal training traffic only (unsupervised setting: no attack labels used)."""

    def fit(self, df_normal):
        self.num_cols = [c for c in df_normal.columns
                         if c not in CATEGORICAL + ["label", "difficulty", "y", "category"]]
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe.fit(df_normal[CATEGORICAL])
        Z = self._raw_matrix(df_normal)
        self.scaler = StandardScaler().fit(Z)
        return self

    def _raw_matrix(self, df):
        num = np.log1p(df[self.num_cols].to_numpy(dtype=float).clip(min=0))
        cat = self.ohe.transform(df[CATEGORICAL])
        return np.hstack([num, cat])

    def transform(self, df):
        Z = self.scaler.transform(self._raw_matrix(df))
        # columns that are constant in normal traffic get std=0 -> sklearn leaves them unscaled;
        # clip extreme values so a single huge feature cannot dominate
        return np.clip(Z, -10, 10)

    @property
    def n_features(self):
        return len(self.num_cols) + sum(len(c) for c in self.ohe.categories_)


def load_dataset():
    """Returns dict with full-dimensional standardised features for all splits."""
    train = load_raw("KDDTrain+.txt")
    test = load_raw("KDDTest+.txt")
    test21 = load_raw("KDDTest-21.txt")
    normal_train = train[train["y"] == 0].reset_index(drop=True)
    pre = Preprocessor().fit(normal_train)
    return {
        "pre": pre,
        "X_normal_pool": pre.transform(normal_train),
        "X_test": pre.transform(test), "y_test": test["y"].to_numpy(),
        "cat_test": test["category"].to_numpy(),
        "X_test21": pre.transform(test21), "y_test21": test21["y"].to_numpy(),
        "cat_test21": test21["category"].to_numpy(),
        "n_train_total": len(train), "n_train_normal": len(normal_train),
    }


def make_split(ds, k, seed, n_train=5000, n_val=5000):
    """Sample disjoint normal train / validation sets, fit PCA(k) on the train set.

    Returns PCA features (standardised) and the angle-encoded version in [0, pi] for the QAE.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds["X_normal_pool"]))
    tr, va = idx[:n_train], idx[n_train:n_train + n_val]
    Xtr_full, Xva_full = ds["X_normal_pool"][tr], ds["X_normal_pool"][va]
    pca = PCA(n_components=k, random_state=seed).fit(Xtr_full)
    f = lambda X: pca.transform(X)
    P = {"train": f(Xtr_full), "val": f(Xva_full),
         "test": f(ds["X_test"]), "test21": f(ds["X_test21"])}
    # standardise PCA outputs using train statistics
    mu, sd = P["train"].mean(0), P["train"].std(0) + 1e-9
    P = {s: (v - mu) / sd for s, v in P.items()}
    # angle encoding: map robust range [1st, 99th percentile] of normal train -> [0, pi]
    lo, hi = np.percentile(P["train"], 1, axis=0), np.percentile(P["train"], 99, axis=0)
    A = {s: np.pi * np.clip((v - lo) / (hi - lo), 0, 1) for s, v in P.items()}
    return {"pca": P, "angles": A, "full_train": Xtr_full, "full_val": Xva_full,
            "explained_var": float(pca.explained_variance_ratio_.sum())}
