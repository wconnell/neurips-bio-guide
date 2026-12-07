#!/usr/bin/env python3
"""Embed, project and cluster the collected papers; write a self-contained site/index.html.

    python build.py 2026                    # sentence-transformers + the config's layout
    python build.py 2026 --method pca       # override the layout (pca, tsne or umap)
    python build.py 2026 --tfidf            # skip the model, use TF-IDF + SVD
    python build.py 2026 --k 10             # fixed cluster count (default: about sqrt(n/3), 6-14)
"""
from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

ROOT = Path(__file__).parent
MODEL = "all-MiniLM-L6-v2"
# Generic words that make poor cluster labels in this corpus.
EXTRA_STOP = {
    "model", "models", "modeling", "data", "learning", "based", "using", "use", "used", "method",
    "methods", "approach", "approaches", "propose", "proposed", "paper", "work", "results", "show",
    "new", "task", "tasks", "performance", "framework", "study", "existing", "novel", "ai", "ml",
    "machine", "large", "different", "however", "while", "across", "including", "present", "also",
    "provide", "demonstrate", "agentic", "agent", "agents", "deep", "rich", "achieve", "introduce", "evaluate", "benchmark", "benchmarks", "real",
    "world", "high", "low", "significant", "significantly", "key", "specific", "address", "via",
}


def doc_text(p: dict) -> str:
    return " ".join([p["title"], p["abstract"], " ".join(p.get("keywords") or [])])


def embed(texts: list[str], force_tfidf: bool) -> tuple[np.ndarray, str]:
    if not force_tfidf:
        try:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(MODEL)
            return m.encode(texts, normalize_embeddings=True, show_progress_bar=False), f"sentence-transformers/{MODEL}"
        except Exception as e:  # model download blocked, package missing, etc.
            print(f"sentence-transformers unavailable ({e}); falling back to TF-IDF")
    X = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.6, sublinear_tf=True, ngram_range=(1, 2)).fit_transform(texts)
    k = max(2, min(100, X.shape[1] - 1, X.shape[0] - 1))
    return normalize(TruncatedSVD(k, random_state=0).fit_transform(X)), "tfidf+svd"


def project(E: np.ndarray, method: str) -> np.ndarray:
    if method == "umap" and len(E) > 10:
        import umap  # umap-learn
        Y = umap.UMAP(n_components=2, n_neighbors=min(15, len(E) - 1), min_dist=0.12, metric="cosine",
                      random_state=0).fit_transform(E)
    elif method == "tsne" and len(E) > 5:
        Y = TSNE(2, perplexity=min(30, max(5, len(E) // 4)), init="pca", random_state=0, metric="cosine").fit_transform(E)
    else:
        Y = PCA(2, random_state=0).fit_transform(E)
    Y = Y - Y.min(0)
    return Y / np.where(Y.max(0) == 0, 1, Y.max(0))


def pick_k(E: np.ndarray, k: int | None) -> np.ndarray:
    n = len(E)
    if n < 4:
        return np.zeros(n, dtype=int)
    # Silhouette swings between the bounds on this kind of data, so default to a readable count:
    # about sqrt(n/3) topics, 6-14 (11 for ~360 papers). --k overrides.
    k = k or int(np.clip(round(np.sqrt(n / 3)), 6, 14))
    return KMeans(min(k, n - 1), n_init=10, random_state=0).fit_predict(E)


def cluster_labels(texts: list[str], labels: np.ndarray, n_terms: int = 3) -> dict[int, str]:
    """Distinctive terms per cluster, by document frequency rather than raw counts.

    A term scores high when a large share of the cluster's papers use it and few papers outside do
    (share_in * log(share_in / share_out)). Terms must appear in several of the cluster's papers, so a
    tool name repeated inside one abstract cannot become the label.
    """
    ids = sorted(set(labels))
    stop = list(ENGLISH_STOP_WORDS | EXTRA_STOP)
    vec = CountVectorizer(stop_words=stop, ngram_range=(1, 2), binary=True, min_df=2,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    try:
        X = vec.fit_transform(texts).tocsc()
    except ValueError:
        return {int(c): f"cluster {c + 1}" for c in ids}
    terms = np.array(vec.get_feature_names_out())
    out = {}
    for c in ids:
        m = labels == c
        n_in, n_out = int(m.sum()), int((~m).sum())
        cnt_in = np.asarray(X[m].sum(0)).ravel()
        cnt_out = np.asarray(X[~m].sum(0)).ravel()
        share_in = cnt_in / max(n_in, 1)
        share_out = (cnt_out + 0.5) / max(n_out, 1)
        score = share_in * np.log((share_in + 1e-9) / share_out)
        score[cnt_in < max(2, 0.12 * n_in)] = -np.inf
        picked: list[str] = []
        for t in terms[np.argsort(-score)]:
            if any(t in q or q in t for q in picked):
                continue  # skip "drug" after "drug discovery"
            picked.append(t)
            if len(picked) == n_terms:
                break
        out[int(c)] = ", ".join(display_case(t, texts) for t in picked)
    return out


def display_case(term: str, texts: list[str]) -> str:
    """Most common original spelling of a term, so "pde" shows as "PDE" and "parkinson" as "Parkinson"."""
    seen: dict[str, int] = {}
    for m in re.finditer(r"\b" + re.escape(term).replace(r"\ ", r"\s+") + r"\b", " ".join(texts), re.I):
        form = re.sub(r"\s+", " ", m.group(0))
        seen[form] = seen.get(form, 0) + 1
    if not seen:
        return term
    # Prefer lowercase when it is common, so sentence-initial capitals don't win.
    best = max(seen, key=seen.get)
    return term if seen.get(term, 0) >= 0.3 * seen[best] else best


def nearest(E: np.ndarray, k: int = 6) -> list[list[int]]:
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    return [list(map(int, np.argsort(-r)[:k])) for r in S]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("year", type=int, nargs="?", default=datetime.now().year)
    ap.add_argument("--method", choices=["pca", "tsne", "umap"], help="layout (default: config `layout`, else pca)")
    ap.add_argument("--tfidf", action="store_true", help="force the TF-IDF fallback")
    ap.add_argument("--k", type=int, help="number of clusters")
    ap.add_argument("--out", default=str(ROOT / "site" / "index.html"))
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "workshops" / f"{a.year}.yaml").read_text())
    a.method = a.method or cfg.get("layout", "pca")
    papers, missing = [], []
    for ws in cfg["workshops"]:
        f = ROOT / "data" / str(a.year) / f"{ws['key']}.json"
        if f.exists():
            papers += json.loads(f.read_text())["papers"]
        else:
            missing.append(ws["key"])
    if missing:
        print(f"no data yet for: {', '.join(missing)}")

    # The same paper can appear in two workshops; keep one point per (workshop, id).
    seen, uniq = set(), []
    for p in papers:
        if (p["workshop"], p["id"]) not in seen:
            seen.add((p["workshop"], p["id"]))
            uniq.append(p)
    papers = uniq

    meta = {"embedding": None, "layout": a.method, "k": 0}
    clusters = {}
    if papers:
        texts = [doc_text(p) for p in papers]
        E, meta["embedding"] = embed(texts, a.tfidf)
        XY = project(E, a.method)
        # With UMAP, cluster on a 10-D UMAP of the embeddings (as BERTopic does) so topics match map regions.
        C = E
        if a.method == "umap" and len(E) > 20:
            import umap
            C = umap.UMAP(n_components=10, n_neighbors=min(15, len(E) - 1), min_dist=0.0, metric="cosine",
                          random_state=0).fit_transform(E)
            C = normalize(C - C.mean(0))
        lab = pick_k(C, a.k)
        names = cluster_labels(texts, lab)
        nn = nearest(E)
        for i, p in enumerate(papers):
            p["x"], p["y"] = round(float(XY[i, 0]), 4), round(float(XY[i, 1]), 4)
            p["cluster"] = int(lab[i])
            p["nn"] = nn[i]
        for c in sorted(set(lab)):
            m = lab == c
            clusters[int(c)] = {"label": names[int(c)], "n": int(m.sum()),
                                "x": round(float(np.median(XY[m, 0])), 4), "y": round(float(np.median(XY[m, 1])), 4)}
        meta["k"] = len(clusters)

    payload = {
        "config": {k: cfg[k] for k in ("year", "conference", "location", "me", "workshops")},
        "papers": papers,
        "clusters": clusters,
        "meta": {**meta, "built_at": datetime.now(timezone.utc).isoformat(timespec="minutes"), "missing": missing},
    }
    tpl = (ROOT / "site" / "template.html").read_text()
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = tpl.replace("/*__DATA__*/null", data).replace("__TITLE__", html.escape(f"{cfg['conference']} life-science workshop guide"))
    Path(a.out).write_text(page)
    print(f"{len(papers)} papers, {meta['k']} clusters, {meta['embedding']}, {a.method} -> {a.out}")


if __name__ == "__main__":
    main()
