# NeurIPS life-science workshop guide

A yearly semantic map of the papers at the NeurIPS life-science workshops, published on GitHub Pages.
Each paper is embedded (Sentence-BERT `all-MiniLM-L6-v2` on `title + keywords + abstract`, ordered so keywords are never truncated by the 256-token window), projected to 2D (UMAP by default, PCA-aligned with isotropic scaling; PCA or t-SNE via `layout`), and clustered (KMeans, labeled with title/keyword-weighted distinctive terms via document-frequency log-likelihood). Cross-listed papers accepted at multiple workshops are merged into a single point while preserving every workshop appearance. Click a paper to highlight its cluster and semantic nearest neighbors. The index below the map groups papers by topic cluster.

Same idea as the [2024 AIDrugX map](https://wconnell.github.io/aidrugx/), widened to several workshops.

```
workshops/<year>.yaml   per-year config: workshops (name, day, OpenReview venue id, links) + "find me" block
collect.py              OpenReview API v2 -> data/<year>/<workshop>.json (accepted papers only)
build.py                embeddings, layout, clusters -> site/index.html (self-contained, data inlined)
site/template.html      the page: vanilla JS + SVG, light/dark, no dependencies
.github/workflows/      scheduled collect + build + Pages deploy
```

## Local run

```bash
uv venv -p 3.12 && uv pip install -r requirements.txt
printf "OPENREVIEW_USERNAME=...\nOPENREVIEW_PASSWORD=...\n" > .env   # gitignored; see "OpenReview access"
.venv/bin/python collect.py 2026
.venv/bin/python build.py 2026          # --method pca, --k 12, --tfidf
open site/index.html
```

## Yearly update

1. Find the venue ids once the workshops are on OpenReview:
   `python collect.py --list-venues 2027 --grep "bio|drug|health|science"` (lists groups under
   `openreview_prefix` with their titles; set the prefix in the new yaml first).
2. Copy `workshops/2026.yaml` to `workshops/2027.yaml`; edit `year`, `conference`, `location`,
   `openreview_prefix`, `layout` (umap, tsne or pca), the `workshops` list (keep `key`s short and stable; an
   optional `note` shows on the workshop card), and the `me` block.
3. Set the repo variable `GUIDE_YEAR=2027` (Settings → Secrets and variables → Actions → Variables),
   or run the workflow by hand with the `year` input.
4. Workshops beyond six: the page has six marker shapes and six palette slots. Add a shape to `SHAPES`
   in `site/template.html` and re-run the palette validator (below) before adding a seventh color.

## OpenReview access

OpenReview answers anonymous note queries with a browser challenge, so `collect.py` logs in when
`OPENREVIEW_USERNAME` / `OPENREVIEW_PASSWORD` are set. For the Action, add both as repository secrets.
A workshop that fails to collect keeps its previous `data/` file, so the site never goes blank.

## GitHub Pages

Settings → Pages → Source: **GitHub Actions**. The workflow rebuilds and deploys from committed `data/` on pushes that touch config, code, or data, and supports manual `workflow_dispatch` to re-run `collect.py` on demand.

## Color and encoding

Workshop identity is encoded with marker **shape** first and color second, plus a direct legend and a
table view. Clusters are not colored (there are usually more than eight); they appear as centroid labels and
as neighbor highlighting.

The six colors are the first six slots of the dataviz reference palette in fixed order. Validator results
(`validate_palette.js`, light paper `#f6f4ef`, dark `#121314`):

| check | light, adjacent | light, all pairs | dark, adjacent | dark, all pairs |
|---|---|---|---|---|
| lightness band, chroma | pass | pass | pass | pass |
| CVD separation | pass (11.8) | **fail** (3.6, green/orange) | pass (10.1) | **fail** (0.4, aqua/magenta) |
| normal-vision floor | pass (20.5) | **fail** (12.4, yellow/orange) | pass (21.1) | **fail** (9.8, yellow/orange) |
| contrast vs surface | warn (4 slots < 3:1) | warn | pass | pass |

All-pairs is the right test for a scatter, and no 6-of-8 subset of the palette passes it in either mode
(only the first three slots do). So color alone cannot identify a workshop here, and the page does not ask it to:

- shapes are assigned so the failing pairs get the most different silhouettes (orange = square,
  yellow = plus, green = down-triangle, aqua = up-triangle, magenta = diamond);
- hovering a workshop card fades every other workshop to gray (one colored series at a time);
- every point's workshop is named in its tooltip, the detail panel and the table;
- the light-mode contrast warning is covered by the legend and table, which carry the names in text.
