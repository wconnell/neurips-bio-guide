#!/usr/bin/env python3
"""Embed, project and cluster the collected papers; write a self-contained site/index.html.

    python build.py 2026                    # sentence-transformers + the config's layout
    python build.py 2026 --method pca       # override the layout (pca, tsne or umap)
    python build.py 2026 --tfidf            # skip the model, use TF-IDF + SVD
    python build.py 2026 --k 8              # fixed cluster count (default: cosine silhouette around sqrt(n/5))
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
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).parent
MODEL = "all-MiniLM-L6-v2"
DECISION_RANK = {"oral": 5, "best paper": 4, "talk": 3, "spotlight": 2, "poster": 1, "accepted": 0}

# Framing words excluded from topic phrase boundaries so labels stay substantive.
EXTRA_STOP = {
    "model", "models", "modeling", "modelling", "data", "learning", "based", "using", "use", "used",
    "method", "methods", "approach", "approaches", "propose", "proposed", "paper", "work", "results",
    "show", "shows", "shown", "new", "task", "tasks", "performance", "framework", "study", "studies",
    "existing", "novel", "ai", "ml", "machine", "large", "different", "however", "while", "across",
    "including", "present", "presents", "also", "provide", "provides", "demonstrate", "demonstrates",
    "agentic", "agent", "agents", "deep", "rich", "achieve", "achieves", "introduce", "introduces",
    "evaluate", "evaluates", "evaluated", "evaluating", "evaluation", "benchmark", "benchmarks",
    "benchmarking", "real", "world", "high", "low", "significant", "significantly", "key", "specific",
    "address", "via", "science", "scientific", "scientist", "scientists", "biology", "biological",
    "research", "system", "systems", "problem", "problems", "analysis", "prediction", "predictions",
    "predictive", "predict", "predicting", "design", "discovery", "language", "llm", "llms",
    "foundation", "representation", "representations", "space", "training", "domain", "autonomous",
    "automated", "function", "computational", "experimental", "information", "level", "multi", "pre",
    "time", "state", "towards", "toward", "beyond", "improving", "understanding", "exploring",
    "assessing", "generalization", "generalisation", "effective", "efficient", "scalable", "robust",
    "accurate", "better", "simple", "fast", "unified", "open", "neural", "network", "networks",
    "classification", "ai-generated", "development", "failure", "modes", "mode",
}


def norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", (title or "").strip().lower())


def doc_text(p: dict) -> str:
    # Put title and keywords before the abstract so 256-token encoders never truncate keywords.
    kw = ", ".join(p.get("keywords") or [])
    return f"{p['title']}. {kw}. {p['abstract']}" if kw else f"{p['title']}. {p['abstract']}"


def merge_papers(raw_papers: list[dict], ws_order: list[str]) -> tuple[list[dict], int]:
    """Deduplicate cross-listed papers while preserving every workshop appearance."""
    order_idx = {k: i for i, k in enumerate(ws_order)}
    seen_exact: set[tuple[str, str]] = set()
    unique_raw: list[dict] = []
    for p in raw_papers:
        key = (p["workshop"], p["id"])
        if key not in seen_exact:
            seen_exact.add(key)
            unique_raw.append(p)

    by_paper: dict[str, dict] = {}
    for p in unique_raw:
        abs_head = norm_title(p.get("abstract", ""))[:80]
        tkey = f"{norm_title(p['title'])}||{abs_head}"
        app = {
            "workshop": p["workshop"],
            "decision": p["decision"],
            "venue": p.get("venue", ""),
            "url": p["url"],
            "pdf": p.get("pdf"),
        }
        if tkey not in by_paper:
            item = dict(p)
            item["workshops"] = [p["workshop"]]
            item["appearances"] = [app]
            by_paper[tkey] = item
        else:
            ex = by_paper[tkey]
            if p["workshop"] not in ex["workshops"]:
                ex["workshops"].append(p["workshop"])
                ex["appearances"].append(app)
            if not ex.get("keywords") and p.get("keywords"):
                ex["keywords"] = p["keywords"]
            if not any(ex.get("affiliations") or []) and any(p.get("affiliations") or []):
                ex["affiliations"] = p["affiliations"]

    merged = list(by_paper.values())
    for p in merged:
        p["appearances"].sort(
            key=lambda a: (-DECISION_RANK.get(a["decision"], 0), order_idx.get(a["workshop"], 999))
        )
        p["workshops"] = [a["workshop"] for a in p["appearances"]]
        best = p["appearances"][0]
        p["workshop"] = best["workshop"]
        p["decision"] = best["decision"]
        p["venue"] = best["venue"]
        p["url"] = best["url"]
        p["pdf"] = best["pdf"]
    return merged, len(unique_raw)


def embed(texts: list[str], force_tfidf: bool) -> tuple[np.ndarray, str, object | None]:
    if not force_tfidf:
        try:
            from sentence_transformers import SentenceTransformer
            try:
                m = SentenceTransformer(MODEL, local_files_only=True)
            except Exception:
                m = SentenceTransformer(MODEL)
            E = m.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return E, f"sentence-transformers/{MODEL}", m
        except Exception as e:
            print(f"sentence-transformers unavailable ({e}); falling back to TF-IDF")
    X = TfidfVectorizer(
        stop_words="english", min_df=2, max_df=0.6, sublinear_tf=True, ngram_range=(1, 2)
    ).fit_transform(texts)
    k = max(2, min(100, X.shape[1] - 1, X.shape[0] - 1))
    return normalize(TruncatedSVD(k, random_state=0).fit_transform(X)), "tfidf+svd", None


def project(E: np.ndarray, method: str) -> tuple[np.ndarray, float]:
    if method == "umap" and len(E) > 10:
        import umap
        Y = umap.UMAP(
            n_components=2,
            n_neighbors=min(15, len(E) - 1),
            min_dist=0.18,
            metric="cosine",
            random_state=0,
            compatibility_layout=True,
        ).fit_transform(E)
    elif method == "tsne" and len(E) > 5:
        Y = TSNE(
            2, perplexity=min(30, max(5, len(E) // 4)), init="pca", random_state=0, metric="cosine"
        ).fit_transform(E)
    else:
        Y = PCA(2, random_state=0).fit_transform(E)

    # Rotate principal axis horizontally and preserve isotropic Euclidean aspect ratio.
    if len(Y) >= 3:
        Y = PCA(2, random_state=0).fit_transform(Y)
        if np.median(Y[:, 0]) < 0:
            Y[:, 0] = -Y[:, 0]
    span = Y.max(0) - Y.min(0)
    scale = float(max(span[0], span[1])) or 1.0
    Y = (Y - Y.min(0)) / scale
    aspect = float(Y[:, 0].max() / (Y[:, 1].max() or 1.0)) if Y[:, 1].max() > 0 else 1.0
    return Y, round(aspect, 4)


def pick_k(E: np.ndarray, k: int | None) -> np.ndarray:
    """Cluster directly in L2-normalized embedding space (spherical k-means) for semantic coherence."""
    n = len(E)
    if n < 4:
        return np.zeros(n, dtype=int)
    if k is not None:
        return KMeans(min(k, n - 1), n_init=30, random_state=0).fit_predict(E)
    target = int(np.clip(round(np.sqrt(n / 5.0)), 6, 10))
    lo, hi = max(4, target - 1), min(n - 1, target + 1)
    best_labels, best_score = None, -1.0
    for cand in range(lo, hi + 1):
        lab = KMeans(cand, n_init=30, random_state=0).fit_predict(E)
        score = silhouette_score(E, lab, metric="cosine")
        if score > best_score:
            best_score = score
            best_labels = lab
    return best_labels


def stem_key(term: str) -> str:
    parts = []
    for w in term.lower().split():
        w = re.sub(
            r"(ifications|ification|ifiers|ifier|ations|ation|ities|ity|ists|ist|ics|ical|ing|ed|es|s)$",
            "",
            w,
        )
        parts.append(w)
    return " ".join(parts)


def display_case(term: str, corpus: str) -> str:
    """Keep acronyms/proper nouns (PDE, CRISPR, Bayesian) while normalizing accidental Title Case."""
    seen: dict[str, int] = {}
    for m in re.finditer(r"\b" + re.escape(term).replace(r"\ ", r"\s+") + r"\b", corpus, re.I):
        form = re.sub(r"\s+", " ", m.group(0))
        seen[form] = seen.get(form, 0) + 1
    if not seen:
        return term
    best = max(seen, key=seen.get)
    # Only keep non-lowercase spelling if it's an acronym/camelCase or consistently capitalized
    if seen.get(term, 0) >= 0.25 * seen[best]:
        return term
    words = best.split()
    out = []
    for w in words:
        if any(c.isupper() for c in w[1:]) or w.isupper() or w in ("Bayesian", "Gaussian", "Markov", "Parkinson", "Alzheimer"):
            out.append(w)
        else:
            out.append(w.lower())
    return " ".join(out)


def extract_segments(p: dict) -> list[str]:
    """Split titles on punctuation and keep each author keyword intact so phrases never bridge boundaries."""
    segs = re.split(r"[:;,\(\)\[\]—–/]| - ", p.get("title") or "")
    segs += list(p.get("keywords") or [])
    return [s.strip() for s in segs if s.strip()]


def cluster_labels(
    papers: list[dict],
    E: np.ndarray,
    labels: np.ndarray,
    encoder: object | None,
) -> dict[int, list[str]]:
    """Contrastive KeyBERT phrase labeling: rank intact title/keyword phrases against cluster centroids."""
    ids = sorted(set(labels))
    stop = set(ENGLISH_STOP_WORDS) | EXTRA_STOP
    corpus = " ".join(doc_text(p) for p in papers)

    doc_phrases: list[set[str]] = []
    phrase_df: dict[str, int] = {}
    for p in papers:
        pset: set[str] = set()
        for seg in extract_segments(p):
            toks = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", seg.lower())
            for n in (1, 2, 3):
                for i in range(len(toks) - n + 1):
                    gram = toks[i : i + n]
                    if gram[0] in stop or gram[-1] in stop:
                        continue
                    if all(w in stop or len(w) <= 2 for w in gram):
                        continue
                    if n == 3 and gram[1] in stop and gram[1] not in ("of", "for", "in", "and"):
                        continue
                    ph = " ".join(gram)
                    pset.add(ph)
        doc_phrases.append(pset)
        for ph in pset:
            phrase_df[ph] = phrase_df.get(ph, 0) + 1

    cands = sorted(ph for ph, df in phrase_df.items() if df >= 2)
    if not cands:
        return {int(c): [f"Topic {int(c) + 1}"] for c in ids}

    centroids = normalize(np.array([E[labels == c].mean(0) for c in ids]))
    if encoder is not None:
        E_cand = encoder.encode(cands, normalize_embeddings=True, show_progress_bar=False)
        sim_mat = E_cand @ centroids.T
    else:
        # TF-IDF fallback: score candidate phrases by document-frequency log-likelihood.
        sim_mat = np.zeros((len(cands), len(ids)))
        for col, c in enumerate(ids):
            m = labels == c
            n_in, n_out = max(int(m.sum()), 1), max(int((~m).sum()), 1)
            for row, ph in enumerate(cands):
                c_in = sum(1 for i in np.where(m)[0] if ph in doc_phrases[i])
                c_out = phrase_df[ph] - c_in
                si = c_in / n_in
                so = (c_out + 0.5) / n_out
                sim_mat[row, col] = si * np.log((si + 1e-9) / so)

    out: dict[int, list[str]] = {}
    connectors = {"of", "for", "in", "and"}
    # Process larger clusters first and avoid reusing the same headline phrase across clusters.
    used_global: set[str] = set()
    for col, c in sorted(enumerate(ids), key=lambda x: -int((labels == x[1]).sum())):
        idxs = np.where(labels == c)[0]
        cnt = np.array([sum(1 for i in idxs if ph in doc_phrases[i]) for ph in cands])
        if encoder is not None and len(ids) > 1:
            other = np.max(np.delete(sim_mat, col, axis=1), axis=1)
            bonus = np.array([0.045 if " " in ph else 0.0 for ph in cands])
            freq = 0.025 * np.log1p(cnt)
            score = sim_mat[:, col] - 0.55 * other + bonus + freq
        else:
            score = sim_mat[:, col].copy()

        min_cnt = 2 if len(idxs) >= 6 else 1
        score[cnt < min_cnt] = -999.0

        picked: list[str] = []
        stems: list[str] = []
        used_words: set[str] = set()
        for idx in np.argsort(-score):
            if score[idx] < -100:
                break
            ph = cands[idx]
            sk = stem_key(ph)
            words = {stem_key(w) for w in ph.split() if w not in connectors}
            if len(picked) < 2 and sk in used_global:
                continue
            if any(ph in q or q in ph or sk in qs or qs in sk for q, qs in zip(picked, stems)):
                continue
            if len(picked) < 2 and words and len(words & used_words) > 0:
                continue
            picked.append(ph)
            stems.append(sk)
            used_words |= words
            if len(picked) == 4:
                break

        for sk in stems[:2]:
            used_global.add(sk)
        out[int(c)] = [display_case(t, corpus) for t in picked] or [f"Topic {int(c) + 1}"]
    return out


def convex_hull(pts: np.ndarray) -> list[list[float]]:
    """Andrew's monotone chain 2D convex hull, rounded for compact JSON."""
    if len(pts) < 3:
        return []
    ordered = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in pts})
    if len(ordered) < 3:
        return []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [[x, y] for x, y in (lower[:-1] + upper[:-1])]


def core_geometry(XY_c: np.ndarray, E_c: np.ndarray) -> tuple[float, float, list[list[float]]]:
    """Anchor label at the 2D median of the cluster's semantic core and hull the inner 75%."""
    centroid = normalize(E_c.mean(0, keepdims=True))[0]
    sims = E_c @ centroid
    core_n = max(3, int(np.ceil(0.55 * len(XY_c))))
    core_pts = XY_c[np.argsort(-sims)[:core_n]]
    cx, cy = float(np.median(core_pts[:, 0])), float(np.median(core_pts[:, 1]))
    dists = np.linalg.norm(XY_c - np.array([cx, cy]), axis=1)
    hull_n = max(3, int(np.ceil(0.75 * len(XY_c))))
    hull_pts = XY_c[np.argsort(dists)[:hull_n]]
    return round(cx, 4), round(cy, 4), convex_hull(hull_pts)


def nearest(E: np.ndarray, k: int = 10) -> list[list[list]]:
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    out = []
    for r in S:
        idxs = np.argsort(-r)[:k]
        out.append([[int(j), round(float(r[j]), 3)] for j in idxs if np.isfinite(r[j])])
    return out


def match_curated_topics(
    E: np.ndarray,
    labels: np.ndarray,
    curated: list[dict],
    encoder: object | None,
) -> dict[int, dict]:
    """Match discovered clusters 1-to-1 to curated YAML topics by centroid cosine similarity."""
    ids = sorted(set(labels))
    if not curated or encoder is None:
        return {}
    centroids = normalize(np.array([E[labels == c].mean(0) for c in ids]))
    seed_texts = [f"{t['title']}. {t.get('subtitle', '')}. {t.get('match', '')}" for t in curated]
    E_seed = encoder.encode(seed_texts, normalize_embeddings=True, show_progress_bar=False)
    sim = centroids @ E_seed.T  # (n_clusters, n_curated)

    # Optimal 1-to-1 assignment (scipy if available, else greedy by descending similarity).
    assigned: dict[int, dict] = {}
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-sim)
        for r, col in zip(rows, cols):
            if sim[r, col] > 0.15:
                assigned[int(ids[r])] = curated[int(col)]
    except Exception:
        pairs = sorted(
            ((float(sim[r, col]), r, col) for r in range(len(ids)) for col in range(len(curated))),
            reverse=True,
        )
        used_r, used_c = set(), set()
        for sc, r, col in pairs:
            if r in used_r or col in used_c or sc <= 0.15:
                continue
            used_r.add(r)
            used_c.add(col)
            assigned[int(ids[r])] = curated[col]
    return assigned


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
    ws_order = [ws["key"] for ws in cfg["workshops"]]

    raw_papers, missing = [], []
    for ws in cfg["workshops"]:
        f = ROOT / "data" / str(a.year) / f"{ws['key']}.json"
        if f.exists():
            raw_papers += json.loads(f.read_text())["papers"]
        else:
            missing.append(ws["key"])
    if missing:
        print(f"no data yet for: {', '.join(missing)}")

    papers, raw_count = merge_papers(raw_papers, ws_order)
    cross_listed = sum(1 for p in papers if len(p["workshops"]) > 1)

    meta = {
        "embedding": None,
        "layout": a.method,
        "k": 0,
        "aspect": 1.0,
        "raw_acceptances": raw_count,
        "cross_listed": cross_listed,
    }
    clusters = {}
    if papers:
        texts = [doc_text(p) for p in papers]
        E, meta["embedding"], encoder = embed(texts, a.tfidf)
        XY, meta["aspect"] = project(E, a.method)
        curated_cfg = cfg.get("topics") or []
        k_override = a.k or (len(curated_cfg) if curated_cfg else None)
        lab = pick_k(E, k_override)
        term_lists = cluster_labels(papers, E, lab, encoder)
        curated_map = match_curated_topics(E, lab, curated_cfg, encoder)
        nn = nearest(E)
        for i, p in enumerate(papers):
            p["x"], p["y"] = round(float(XY[i, 0]), 4), round(float(XY[i, 1]), 4)
            p["cluster"] = int(lab[i])
            p["nn"] = nn[i]
        for c in sorted(set(lab)):
            m = lab == c
            terms = term_lists[int(c)]
            cx, cy, hull = core_geometry(XY[m], E[m])
            cur = curated_map.get(int(c))
            primary = cur["title"] if cur else terms[0]
            secondary = cur.get("subtitle", "") if cur else (terms[1] if len(terms) > 1 else "")
            clusters[int(c)] = {
                "title": primary,
                "subtitle": secondary,
                "label": f"{primary} · {secondary}" if secondary else primary,
                "terms": terms,
                "n": int(m.sum()),
                "x": cx,
                "y": cy,
                "hull": hull,
            }
        meta["k"] = len(clusters)

    payload = {
        "config": {k: cfg[k] for k in ("year", "conference", "location", "me", "workshops")},
        "papers": papers,
        "clusters": clusters,
        "meta": {**meta, "built_at": datetime.now(timezone.utc).isoformat(timespec="minutes"), "missing": missing},
    }
    tpl = (ROOT / "site" / "template.html").read_text()
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (
        tpl.replace("/*__DATA__*/null", data)
        .replace("__TITLE__", html.escape(f"{cfg['conference']} Life-Science Workshops"))
    )
    Path(a.out).write_text(page)
    print(f"{len(papers)} unique papers ({raw_count} acceptances, {cross_listed} cross-listed), {meta['k']} clusters, {meta['embedding']}, {a.method} -> {a.out}")


if __name__ == "__main__":
    main()
