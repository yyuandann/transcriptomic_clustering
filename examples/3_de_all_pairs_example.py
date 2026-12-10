"""
Step 3 — markers: exhaustive pairwise DE with de_all_pairs, on the FINAL clusters.

Computes DE for every pair of clusters once, writes the results as binned parquet, then queries
pairs and cluster markers from it -- scrattch.bigcat's de_all_pairs + de_parquet/de_summary
workflow: compute once -> persist -> query later. Run it on the final merged clustering from
step 2 (or the hicatMPI pipeline).

Sizing: the per-gene detail costs ~300 bytes/row (all pairs of 454 clusters ~ 30 GB), so results
stream to parquet partitioned by cluster bin; nothing has to fit in memory. Requires pyarrow.
For a small number of pairs there is also an in-memory form (drop out_dir/summary_dir; returns
(summary, detail) DataFrames).

Output-format and query details (column semantics, orientation conventions, efficient lookups):
docs/tests_aligning_to_bigcat/6_de_all_pairs_R_vs_python.md and the de_all_pairs docstrings.

Next step: 4_post_clustering_qc_example.py (doublet / low-quality calls from this parquet).
"""
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(1, '/allen/programs/celltypes/workgroups/rnaseqanalysis/dyuan/tool/transcriptomic_clustering/')
import transcriptomic_clustering as tc
from transcriptomic_clustering.de_all_pairs import (
    select_top_pos_markers_ds, select_pos_markers_ds, select_markers_pair_group_ds
)

# Everything this script writes goes under OUT_DIR (the parquet datasets, the marker cache, the
# marker csv). Step 4 reads the same directories.
OUT_DIR = '/path/to/your/de_out'
DE_PARQUET = os.path.join(OUT_DIR, 'de_parquet')     # per-gene detail   (R out.dir)
DE_SUMMARY = os.path.join(OUT_DIR, 'de_summary')     # per-pair summary  (R summary.dir)
os.makedirs(OUT_DIR, exist_ok=True)

# One threshold dict, mirroring scrattch.bigcat's de_param(). Log-scale thresholds are
# ln-converted: R normalizes with log2(CPM+1), this package with ln(CPM+1), so R's low.th=1 and
# lfc.th=1 (log2) both become ln(2)=0.6931472. de_all_pairs consumes the gene-level filters;
# score_thresh/min_genes are carried for the downstream merge/QC steps.
THRESHOLDS = {
    'low_thresh': 0.6931472,      # R low.th    = 1 (log2)
    'padj_thresh': 0.01,          # R padj.th
    'lfc_thresh': 0.6931472,      # R lfc.th    = 1 (log2)
    'q1_thresh': 0.5,             # R q1.th
    'q2_thresh': None,            # R q2.th
    'qdiff_thresh': 0.7,          # R q.diff.th
    'cluster_size_thresh': 10,    # R min.cells
    'score_thresh': 150,          # R de.score.th
    'min_genes': 5,               # R min.genes
}

adata = sc.read('/path/to/normalized_adata.h5ad')          # adata.X already ln(CPM+1) normalized

# The clustering csv is KEYED BY CELL NAME (sample_id, cl) -- from 2_final_merging_example.py
# (clusters_final.csv) or the hicatMPI pipeline (out/clusters_after_final_merge.csv). Join by name,
# never by row position, and fail loudly if adata and clustering are out of sync.
labels = pd.read_csv('/path/to/your/clusters_final.csv', index_col=0)['cl'].astype(str)
labels.index = labels.index.astype(str)
labels = labels.reindex(adata.obs_names)
if labels.isna().any():
    raise ValueError(f"{int(labels.isna().sum())} cells in the adata have no cluster label "
                     f"-- the adata and the clustering are out of sync")
cluster_assignments = {c: np.flatnonzero((labels == c).to_numpy()) for c in labels.unique()}

# de_all_pairs works from cluster statistics, not the cell matrix
cluster_by_obs = np.empty(adata.n_obs, dtype=object)
for label, idx in cluster_assignments.items():
    cluster_by_obs[idx] = label
means, present, variances = tc.get_cluster_means(
    adata, cluster_assignments, cluster_by_obs, low_th=THRESHOLDS['low_thresh']
)
cl_size = {label: len(idx) for label, idx in cluster_assignments.items()}

# ---- compute all pairs, stream to parquet --------------------------------------------------------
# cl_bin pins the on-disk layout (R cl.bin, cl.bin.size=100): partitions stay identical across
# runs, and de_all_pairs saves it to <dir>/_cl_bin.json so read_de_pairs finds it automatically.
cl_bin = tc.make_cl_bin(cluster_assignments.keys(), bin_size=100)
tc.de_all_pairs(
    means, variances, present, cl_size, THRESHOLDS,
    top_n=500,                   # R de_selected_pairs default
    out_dir=DE_PARQUET,
    summary_dir=DE_SUMMARY,
    cl_bin=cl_bin,
    n_jobs=16,                   # bin-pairs computed in parallel (R mc.cores)
    overwrite=False,             # False: re-running after a kill resumes, skipping finished bin-pairs.
                                 # True: fresh start -- DELETES all previous de_all_pairs output in
                                 # DE_PARQUET / DE_SUMMARY first, then recomputes everything. Use it
                                 # after changing the input data (new data is not detected on resume).
)

# ---- query it -------------------------------------------------------------------------------------
# summary: one row per pair [pair, P1, P2, up_num, down_num, num, up_score, down_score, score];
# small enough to load whole. detail: one row per gene; query specific pairs so only their
# partitions are read (either orientation works).
summary = tc.read_de_pairs(DE_SUMMARY)
print(summary.nsmallest(10, 'score'))                              # most-similar pairs
one_pair = tc.read_de_pairs(DE_PARQUET, pairs=[('3', '17')])     # per-gene detail for one pair

# ---- marker queries: read the DE_PARQUET written above, no new DE is computed --------------------
# Three queries, three functions (all validated against R: docs/tests_aligning_to_bigcat/7_*.md).
all_clusters = list(cluster_assignments.keys())

# query 1 -- top markers per cluster: the 3 genes most often top-ranked when the cluster is compared
# with every other cluster. Fixed size (n_markers per cluster).
top_markers = select_top_pos_markers_ds(DE_PARQUET, clusters=all_clusters, n_markers=3)
# write the top markers to csv: one row per cluster, genes comma-joined in rank order
# (reading it back: end of script)
pd.Series({c: ','.join(g) for c, g in top_markers.items()}, name='markers') \
  .rename_axis('cl').to_csv(os.path.join(OUT_DIR, 'cluster_top_markers.csv'))

# query 2 -- combo markers per cluster: a small gene set that separates it from EVERY other cluster,
# not just most -- starts from the top marker, then adds genes for the comparisons still uncovered.
# Variable size.
# Settings follow the production run yzizhen/joint_analysis/wb_multi/select_combo_markers.R.
pos_markers = select_pos_markers_ds(
    DE_PARQUET,
    clusters=all_clusters,      # R cl: the comparison set. Within-subclass markers: that subclass's clusters
    select_cl=None,             # R select.cl: which clusters get markers (None = all of `clusters`)
    genes=None,                 # R genes: candidate genes, e.g. select.markers or a TF list (None = all)
    n_markers=1,                # R n.markers: times each comparison must be covered
    max_genes=1000,             # R max.genes: cap on combo size (R default 50)
    cl_means=means,             # R cl.means: clusters x genes, do NOT transpose (None = no fold-change check)
    lfc_th=2 * np.log(2),       # R lfc.th=2 is log2; our means are ln
    out_dir=os.path.join(OUT_DIR, 'marker_cache'),  # R out.dir: per-cluster cache
    overwrite=False,            # False = reuse cached clusters, so a killed run resumes
    n_jobs=16,                  # R mc.cores: clusters computed in parallel, same result as serial
)
# write the combo markers to csv: same layout, genes in pick order
pd.Series({c: ','.join(g) for c, g in pos_markers.items()}, name='markers') \
  .rename_axis('cl').to_csv(os.path.join(OUT_DIR, 'cluster_combo_markers.csv'))

# query 3 -- subclass markers, from the same cluster-level DE: a subclass is treated as a group of
# clusters (g1) and compared with the other clusters of its class (g2); a marker must hold for the
# subclass's clusters against those. No subclass-level DE run is needed.
# Follows yzizhen/joint_analysis/wb/subclass.markers.R. Needs a cluster annotation table (R cl.df)
# with columns cl, subclass_id_label, class_label.
cl_df = pd.read_csv('/path/to/cluster_annotation.csv', dtype={'cl': str})
cl_df = cl_df[cl_df['cl'].isin(all_clusters)]
subclass_markers = {}
for sb, grp in cl_df.groupby('subclass_id_label'):
    g1 = list(grp['cl'])
    cls = grp['class_label'].iloc[0]
    g2 = [c for c in cl_df.loc[cl_df['class_label'] == cls, 'cl'] if c not in g1]   # same class
    if not g2:
        g2 = [c for c in all_clusters if c not in g1]                                # R fallback: all others
    # candidates: genes expressed (mean >= 1.5 log2) in >= 60 % of the subclass's clusters
    cand = set(means.columns[(means.loc[g1] >= 1.5 * np.log(2)).mean(axis=0) >= 0.6])
    # seed: a gene named in the subclass label, if any (R default.markers); else the function's top-1
    seed = [g for g in sb.split() if g in cand] or None
    subclass_markers[sb] = select_markers_pair_group_ds(
        DE_PARQUET, g1, g2,
        genes=cand,
        n_markers=1,
        select_sign=('up',),
        max_genes=5,                # R max.genes=5
        default_markers=seed,
        cl_means=means,             # clusters x genes, ln
        lfc_th=2 * np.log(2),       # R lfc.th=2 (log2)
    )
# write the subclass markers to csv: same layout, keyed by subclass
pd.Series({sb: ','.join(g) for sb, g in subclass_markers.items()}, name='markers') \
  .rename_axis('subclass').to_csv(os.path.join(OUT_DIR, 'subclass_markers.csv'))

# ---- reading a marker csv back into {cluster: [gene, ...]} (same code for either file) -------------
# dtype keeps labels as strings ('1', not 1); an empty marker list is saved as a blank field.
df = pd.read_csv(os.path.join(OUT_DIR, 'cluster_combo_markers.csv'), dtype={'cl': str}).fillna('')
combo_markers = {c: s.split(',') if s else [] for c, s in zip(df['cl'], df['markers'])}
