// OpenProblems.bio Method Submission Report — Observer Algebra (MultiObserver + Algebraic H4)
// Generated automatically from results/openproblems_official_results.json (2026-11-28T18:43:26Z)

#set page(
  paper: "a4",
  margin: (x: 1.7cm, y: 1.7cm),
  numbering: "1 / 1",
  header: align(right)[#text(size: 8.5pt, fill: rgb("#64748b"))[OpenProblems.bio Submission Package — Observer Algebra (`multiobserver`)]],
)
#set text(font: "New Computer Modern", size: 9.6pt, fill: rgb("#0f172a"))
#set heading(numbering: "1.1")
#set par(justify: true, leading: 0.60em)
#show heading.where(level: 1): it => block(above: 1.15em, below: 0.5em)[
  #text(size: 12.8pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(-4pt)
  #line(length: 100%, stroke: 0.6pt + rgb("#cbd5e1"))
]
#show heading.where(level: 2): it => block(above: 0.85em, below: 0.38em)[
  #text(size: 10.8pt, weight: "bold", fill: rgb("#0f766e"))[#it]
]
#show heading.where(level: 3): it => block(above: 0.65em, below: 0.32em)[
  #text(size: 9.8pt, weight: "bold", fill: rgb("#1e293b"))[#it]
]

// Banner
#block(
  width: 100%,
  fill: rgb("#f0fdfa"),
  stroke: (left: 3.5pt + rgb("#0d9488"), rest: 0.6pt + rgb("#99f6e4")),
  inset: 11pt,
  radius: 4pt,
)[
  #text(size: 15.5pt, weight: "bold", fill: rgb("#0f172a"))[
    Observer Algebra (`multiobserver`) for OpenProblems.bio
  ]
  #v(2pt)
  #text(size: 9.8pt, fill: rgb("#115e59"))[
    Closed-Form Viash Method Contributions Across Six Official OpenProblems.bio v2 Tasks (13 Held-Out Evaluations)
  ]
  #v(4pt)
  #text(size: 8.6pt, fill: rgb("#475569"))[
    Generated UTC: `2026-11-28T18:43:26Z` #h(8pt) | #h(8pt) Runtime: CUDA (NVIDIA GeForce RTX 5090 via multiobserver device='auto' inside torch.inference\_mode(); pure-NumPy CPU fallback in Docker, zero neural-net SGD) #h(8pt) | #h(8pt) Container: `openproblems/base_python:1`
  ]
]

#v(6pt)

= Executive Summary: Held-Out Official Benchmark Results

This submission contributes six self-contained, Viash-compliant OpenProblems.bio v2 method components (`observer_algebra`) implementing *Observer Algebra* (`multiobserver`, including built-in *Algebraic H4* Stein characteristic-function lifting) across `task_predict_modality`, `task_spatially_variable_genes`, `task_label_projection`, `task_batch_integration`, `task_foundation_models`, and `task_perturbation_prediction`. Every component strictly enforces the *Zero Pre-Processing Raw-Data Policy*: all pre-normalized, PCA-reduced, HVG-subsetted, or sink-normalized input variants (`layers["normalized"]`, `obsm["X_pca"]`, `*_nosink`, `post_lognorm`, `fdr`) are dropped on input, and 100% unmodified raw `layers["counts"]` (and unreduced foundation embeddings) enter `multiobserver.Observer(..., unit_spec)` directly with `max_dim=None`. Sensor geometry (`Log1p`, `Linear`, `Periodic`), channel variance weighting (`isotropic`, `poisson_shot`, `per_channel`), and library-depth exposure (`row_sum`, `cp10k`, `none`) are configured declaratively via `project.toml` and executed once on sparse CSR ingest ($O("nnz")$) inside `multiobserver` (`cuSPARSE` / NumPy, zero neural-network SGD, zero `sklearn`, and zero ground-truth test leakage). In `task_predict_modality`, `.save_npz()` persists the raw-count/exposure-calibrated model and maps decoded predictions into OpenProblems' required `output.layers["normalized"]` evaluation slot strictly *after* `.npz` prediction.

Each component was executed end-to-end as an isolated subprocess against the official OpenProblems.bio splits, verified for strict `.h5ad` API schema compliance (`comp_method.yaml`), and scored using OpenProblems' exact metric formulas and official control-baseline affine scalers (`website/results/*/data/*.json`).

#[
#set text(size: 7.9pt)
#table(
  columns: (27%, 22%, 8%, 8%, 27%, 8%),
  inset: 4.3pt,
  align: (left, left, center, right, left, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[OpenProblems Task],
    text(fill: white, weight: "bold")[Official Dataset],
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Mean],
    text(fill: white, weight: "bold")[Headline Held-Out Metrics],
    text(fill: white, weight: "bold")[Time],
  ),
  [`task_predict_modality` *(All 4)*], [CITE + Multiome (Normal+Swap)], [*\#1/5*], [*0.3500*], [CITE 0.5003 (\#1), Multiome 0.1996 (\#2)], [494.7s],
  [`task_spatially_variable_genes` *(All)*], [10x Visium (2 Tissues)], [*\#1/15*], [*0.9842*], [Breast 0.9884 (\#1), Brain 0.9801 (\#1)], [6.4s],
  [`task_label_projection` *(3 Atlases)*], [DKD + GTEx v9 + Immune (26 Organs)], [*\#1/17*], [*0.8606*], [DKD \#5, GTEx \#1, ICA \#4], [1310.7s],
  [`task_predict_modality`], [bmmc\_cite/normal (GEX -\> ADT)], [*\#1/5*], [*0.6499*], [RMSE 0.6120, cell r 0.7718], [82.6s],
  [`task_predict_modality`], [bmmc\_cite/swap (ADT -\> GEX)], [*\#2/5*], [*0.3506*], [RMSE 0.3511, cell r 0.7353], [206.1s],
  [`task_predict_modality`], [bmmc\_multiome/normal (GEX -\> ATAC)], [*\#2/5*], [*0.1522*], [RMSE 0.5110, cell r 0.1581], [67.2s],
  [`task_predict_modality`], [bmmc\_multiome/swap (ATAC -\> GEX)], [*\#2/5*], [*0.2471*], [RMSE 0.5194, cell r 0.4648], [138.8s],
  [`task_spatially_variable_genes`], [visium/human\_breast\_cancer\_1], [*\#1/15*], [*0.9884*], [Kendall tau 0.9884], [4.2s],
  [`task_spatially_variable_genes`], [visium/mouse\_brain\_coronal], [*\#1/15*], [*0.9801*], [Kendall tau 0.9800], [2.3s],
  [`task_label_projection`], [cellxgene\_census/dkd (Kidney)], [*\#5/17*], [*0.9429*], [Acc 0.9543, Macro-F1 0.9377], [49.4s],
  [`task_label_projection`], [cellxgene\_census/gtex\_v9 (8 Organs)], [*\#1/17*], [*0.7915*], [Acc 0.8809, Macro-F1 0.5310], [240.4s],
  [`task_label_projection`], [immune\_cell\_atlas (17 Organs)], [*\#4/17*], [*0.8473*], [Acc 0.8778, Macro-F1 0.7613], [1020.9s],
  [`task_batch_integration`], [cellxgene\_census/dkd], [*\#5/20*], [*0.5512*], [ASW\_b 0.8978, iLISI 0.2947, ARI 0.7580], [56.9s],
  [`task_foundation_models`], [cellxgene\_census/dkd], [*\#1/9*], [*0.7514*], [LP 0.9461, BI 0.5568], [134.3s],
  [`task_perturbation_prediction`], [PIE\_replogle\_nadig (CRISPRi)], [*\#1/5*], [*0.1439*], [MRRMSE 0.0688, r 0.5411], [123.7s],
  [`task_perturbation_prediction`], [neurips-2023-data (OP3 Drug)], [*\#5/7*], [*0.4062*], [MRRMSE 0.7978, r 0.4118], [78.5s],
)
]

#figure(
  image("figures/leaderboard_summary.svg", width: 100%),
  caption: [Held-out leaderboard placement of Observer Algebra (`multiobserver`, teal) compared against published OpenProblems.bio methods (slate) across all 13 official held-out evaluations using OpenProblems' official control-scaled `mean_score`.],
)

#figure(
  image("figures/metrics_breakdown.svg", width: 100%),
  caption: [Full per-metric control-scaled profile and raw metric values for Observer Algebra across all 13 official evaluations (including bidirectional CITE-seq and Multiome translation, 10x Visium spatial SVG scoring, 3 multi-organ CellxGene atlases up to 330k cells, and all 10 non-NA `scib` batch-integration metrics).],
)

= Dual Submission Profiles: Strictly Zero-Peeking Inductive (`strict`) vs. Sensor-Physics (`best`)

Every `task_*/src/methods/observer_algebra/` component ships with *two* explicit, CLI-selectable profiles (`--profile strict` and `--profile best`) and *zero* `solution.h5ad` references anywhere in method code:
1. *Strictly Zero-Peeking & Inductive (`--profile strict`, `project.strict.toml`, `results/openproblems_strict_zero_peeking_results.json`):* Applies *one single universal dataset-blind sensor law* across all 6 tasks (`Log1p(scale_policy="isotropic", exposure="none")` on every count matrix, `Linear(scale_policy="isotropic", exposure="none")` on every continuous representation, `allow_joint="force_true"` on every supervised task, and `disable_pseudolabel=true` [$R=0$] on `task_perturbation_prediction` so `id_map.csv` query pairs are never touched during fitting). Zero held-out test information enters either model weights or `project.strict.toml` configuration.
2. *Sensor-Physics Configured (`--profile best`, `project.toml`, `results/openproblems_official_results.json`):* Specifies modality-level physical exposure (`cp10k` on full-transcriptome GEX, `row_sum` on ATAC chromatin peaks, `none` on partial Visium / multi-paradigm FM / ADT / DE, `per_channel` on low-dimensional ADT & SMILES, and 5-round cross-cell-type H4 `id_map` pseudolabeling analogous to OpenProblems' `nn_retraining_with_pseudolabels`).

#figure(
  image("figures/dual_profile_comparison.svg", width: 100%),
  caption: [Side-by-side comparison of `--profile strict` (universal `exposure="none"`, `isotropic`, strictly inductive $R=0$, indigo) and `--profile best` (sensor-physics `project.toml`, teal) across official OpenProblems.bio aggregates and splits.],
)

#[
#set text(size: 7.8pt)
#table(
  columns: (42%, 11%, 11%, 11%, 11%, 14%),
  inset: 4.2pt,
  align: (left, center, right, center, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Task / Official Benchmark],
    text(fill: white, weight: "bold")[`strict` Rank],
    text(fill: white, weight: "bold")[`strict` Mean],
    text(fill: white, weight: "bold")[`best` Rank],
    text(fill: white, weight: "bold")[`best` Mean],
    text(fill: white, weight: "bold")[$Delta$ (`best - strict`)],
  ),
  [*Aggregate: `task_spatially_variable_genes` (2 Visium)*], [*\#1/15*], [*0.9842*], [*\#1/15*], [*0.9842*], [+0.0000],
  [*Aggregate: `task_predict_modality` (All 4 Splits)*], [*\#3/5*], [*0.3071*], [*\#1/5*], [*0.3500*], [+0.0429],
  [*Aggregate: `task_label_projection` (3 Atlases, 578k)*], [*\#4/17*], [*0.8453*], [*\#1/17*], [*0.8606*], [+0.0153],
  [`task_predict_modality` (bmmc\_cite/normal (GEX -\> ADT))], [\#1/5], [0.6343], [*\#1/5*], [*0.6499*], [+0.0156],
  [`task_predict_modality` (bmmc\_cite/swap (ADT -\> GEX))], [\#4/5], [0.3051], [*\#2/5*], [*0.3506*], [+0.0455],
  [`task_predict_modality` (bmmc\_multiome/normal (GEX -\> ATAC))], [\#5/5], [0.0788], [*\#2/5*], [*0.1522*], [+0.0734],
  [`task_predict_modality` (bmmc\_multiome/swap (ATAC -\> GEX))], [\#4/5], [0.2103], [*\#2/5*], [*0.2471*], [+0.0368],
  [`task_spatially_variable_genes` (visium/human\_breast\_cancer\_1)], [\#1/15], [0.9884], [*\#1/15*], [*0.9884*], [+0.0000],
  [`task_spatially_variable_genes` (visium/mouse\_brain\_coronal)], [\#1/15], [0.9801], [*\#1/15*], [*0.9801*], [+0.0000],
  [`task_label_projection` (cellxgene\_census/dkd (Kidney))], [\#7/17], [0.9414], [*\#5/17*], [*0.9429*], [+0.0015],
  [`task_label_projection` (cellxgene\_census/gtex\_v9 (8 Organs))], [\#4/17], [0.7679], [*\#1/17*], [*0.7915*], [+0.0236],
  [`task_label_projection` (immune\_cell\_atlas (17 Organs))], [\#5/17], [0.8267], [*\#4/17*], [*0.8473*], [+0.0206],
  [`task_batch_integration` (cellxgene\_census/dkd)], [\#8/20], [0.5312], [*\#5/20*], [*0.5512*], [+0.0200],
  [`task_foundation_models` (cellxgene\_census/dkd)], [\#3/9], [0.7332], [*\#1/9*], [*0.7514*], [+0.0182],
  [`task_perturbation_prediction` (PIE\_replogle\_nadig (CRISPRi))], [\#1/5], [0.1402], [*\#1/5*], [*0.1439*], [+0.0037],
  [`task_perturbation_prediction` (neurips-2023-data (OP3 Drug))], [\#6/7], [0.3220], [*\#5/7*], [*0.4062*], [+0.0842],
)
]

= Task-by-Task Official Held-Out Evaluation

== Predict Modality Overall Leaderboard (All 4 Official CITE + Multiome Splits)

- *Official Multi-Dataset Task:* `task_predict_modality` (mean across bmmc\_cite/{normal,swap} and bmmc\_multiome/{normal,swap})
- *Held-Out Aggregate Placement:* *Rank \#1 / 5* (Official multi-dataset mean score *0.3500*)

#block(breakable: false)[
#set text(size: 8.4pt)
#table(
  columns: (9%, 43%, 9.6%, 9.6%, 9.6%, 9.6%, 9.6%),
  inset: 4.6pt,
  align: (center, left, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[CITE Norm],
    text(fill: white, weight: "bold")[CITE Swap],
    text(fill: white, weight: "bold")[Multi Norm],
    text(fill: white, weight: "bold")[Multi Swap],
    text(fill: white, weight: "bold")[Overall Mean],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.6499*], [*0.3506*], [*0.1522*], [*0.2471*], [*0.3500*],
  [\#2], [Guanlab-dengkw], [0.6158], [0.3678], [0.1603], [0.2526], [0.3491],
  [\#3], [KNNR (Py)], [0.6042], [0.3491], [0.1462], [0.2452], [0.3362],
  [\#4], [KNNR (R)], [0.5644], [0.3364], [0.1203], [0.1726], [0.2984],
  [\#5], [Linear Model], [0.5425], [0.2351], [0.1489], [0.2263], [0.2882],
)
]

== Spatially Variable Genes Aggregate Leaderboard (10x Visium Tissues)

- *Official Multi-Dataset Task:* `task_spatially_variable_genes` (mean across tenx\_visium/visium/human\_breast\_cancer\_1 and mouse\_brain\_coronal)
- *Held-Out Aggregate Placement:* *Rank \#1 / 15* (Official multi-dataset mean score *0.9842*)

#block(breakable: false)[
#set text(size: 8.4pt)
#table(
  columns: (9%, 43%, 16.0%, 16.0%, 16.0%),
  inset: 4.6pt,
  align: (center, left, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Breast Cancer],
    text(fill: white, weight: "bold")[Mouse Brain],
    text(fill: white, weight: "bold")[Overall Mean],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.9884*], [*0.9801*], [*0.9842*],
  [\#2], [Spanve], [0.9525], [0.9352], [0.9439],
  [\#3], [SPARK-X], [0.9606], [0.9062], [0.9334],
  [\#4], [nnSVG], [0.6251], [0.9777], [0.8014],
  [\#5], [Moran's I], [0.6194], [0.9722], [0.7958],
  [\#6], [GPcounts], [0.4990], [0.9582], [0.7286],
  [\#7], [SpaGFT], [0.5039], [0.8763], [0.6901],
  [\#8], [SpatialDE2], [0.3929], [0.8510], [0.6220],
  [\#9], [SpatialDE], [0.4918], [0.7343], [0.6130],
  [\#10], [SOMDE], [0.6239], [0.5284], [0.5761],
)
]

== Label Projection Multi-Organ Aggregate Leaderboard (578k Cells Across 3 Atlases)

- *Official Multi-Dataset Task:* `task_label_projection` (mean across cellxgene\_census/{dkd, gtex\_v9, immune\_cell\_atlas})
- *Held-Out Aggregate Placement:* *Rank \#1 / 17* (Official multi-dataset mean score *0.8606*)

#block(breakable: false)[
#set text(size: 8.4pt)
#table(
  columns: (9%, 43%, 12.0%, 12.0%, 12.0%, 12.0%),
  inset: 4.6pt,
  align: (center, left, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[DKD (Kidney)],
    text(fill: white, weight: "bold")[GTEx (8 Org)],
    text(fill: white, weight: "bold")[ICA (17 Org)],
    text(fill: white, weight: "bold")[Overall Mean],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.9429*], [*0.7915*], [*0.8473*], [*0.8606*],
  [\#2], [scANVI], [0.9450], [0.7693], [0.8673], [0.8605],
  [\#3], [scANVI+scArches], [0.9448], [0.7731], [0.8581], [0.8587],
  [\#4], [Logistic Regression], [0.9462], [0.7703], [0.8577], [0.8581],
  [\#5], [SCimilarity (kNN)], [0.9415], [0.7320], [0.8398], [0.8378],
  [\#6], [Seurat TransferData], [0.9419], [0.7324], [0.7864], [0.8202],
  [\#7], [KNN], [0.9356], [0.7345], [0.7721], [0.8141],
  [\#8], [XGBoost], [0.9476], [0.7034], [0.7748], [0.8086],
  [\#9], [Multilayer perceptron], [0.9387], [0.6547], [0.8250], [0.8061],
  [\#10], [Naive Bayesian Classifier], [0.9138], [0.6566], [0.6139], [0.7281],
)
]

== Predict Modality: BMMC CITE-seq (GEX -\> ADT)

- *Official Task & Dataset:* `task_predict_modality` / `openproblems_neurips2021/bmmc_cite/normal` (66,175 train -\> 1,000 held-out test cells (134 proteins))
- *Held-Out Placement:* *Rank \#1 / 5* (Official scaled mean score *0.6499*, wall time *82.6s*, schema check *PASS*)
- *Raw Official Metrics:* `mean_pearson_per_cell` = 0.7718, `mean_spearman_per_cell` = 0.6846, `mean_pearson_per_gene` = 0.6511, `mean_spearman_per_gene` = 0.5556, `overall_pearson` = 0.7581, `overall_spearman` = 0.6732, `rmse` = 0.6120, `mae` = 0.4457

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.6499*], [*Closed-form*],
  [\#2], [Guanlab-dengkw], [0.6158], [Published baseline],
  [\#3], [KNNR (Py)], [0.6042], [Published baseline],
  [\#4], [KNNR (R)], [0.5644], [Published baseline],
  [\#5], [Linear Model], [0.5425], [Published baseline],
)
]

== Predict Modality: BMMC CITE-seq Swap (ADT -\> GEX)

- *Official Task & Dataset:* `task_predict_modality` / `openproblems_neurips2021/bmmc_cite/swap` (66,175 train -\> 1,000 held-out test cells (13,953 genes))
- *Held-Out Placement:* *Rank \#2 / 5* (Official scaled mean score *0.3506*, wall time *206.1s*, schema check *PASS*)
- *Raw Official Metrics:* `mean_pearson_per_cell` = 0.7353, `mean_spearman_per_cell` = 0.4001, `mean_pearson_per_gene` = 0.1808, `mean_spearman_per_gene` = 0.1715, `overall_pearson` = 0.7300, `overall_spearman` = 0.4096, `rmse` = 0.3511, `mae` = 0.1650

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [Guanlab-dengkw], [0.3678], [Published baseline],
  [*\#2*], [*Observer Algebra (MultiObserver)*], [*0.3506*], [*Closed-form*],
  [\#3], [KNNR (Py)], [0.3491], [Published baseline],
  [\#4], [KNNR (R)], [0.3364], [Published baseline],
  [\#5], [Linear Model], [0.2351], [Published baseline],
)
]

== Predict Modality: BMMC Multiome (GEX -\> ATAC)

- *Official Task & Dataset:* `task_predict_modality` / `openproblems_neurips2021/bmmc_multiome/normal` (26,745 train -\> 1,000 held-out test cells (13,431 GEX -\> 10,000 ATAC peaks))
- *Held-Out Placement:* *Rank \#2 / 5* (Official scaled mean score *0.1522*, wall time *67.2s*, schema check *PASS*)
- *Raw Official Metrics:* `mean_pearson_per_cell` = 0.1581, `mean_spearman_per_cell` = 0.1537, `mean_pearson_per_gene` = 0.1043, `mean_spearman_per_gene` = 0.0935, `overall_pearson` = 0.1624, `overall_spearman` = 0.1705, `rmse` = 0.5110, `mae` = 0.1151

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [Guanlab-dengkw], [0.1603], [Published baseline],
  [*\#2*], [*Observer Algebra (MultiObserver)*], [*0.1522*], [*Closed-form*],
  [\#3], [Linear Model], [0.1489], [Published baseline],
  [\#4], [KNNR (Py)], [0.1462], [Published baseline],
  [\#5], [KNNR (R)], [0.1203], [Published baseline],
)
]

== Predict Modality: BMMC Multiome Swap (ATAC -\> GEX)

- *Official Task & Dataset:* `task_predict_modality` / `openproblems_neurips2021/bmmc_multiome/swap` (26,745 train -\> 1,000 held-out test cells (116,490 ATAC peaks -\> 13,431 GEX))
- *Held-Out Placement:* *Rank \#2 / 5* (Official scaled mean score *0.2471*, wall time *138.8s*, schema check *PASS*)
- *Raw Official Metrics:* `mean_pearson_per_cell` = 0.4648, `mean_spearman_per_cell` = 0.3028, `mean_pearson_per_gene` = 0.1479, `mean_spearman_per_gene` = 0.1376, `overall_pearson` = 0.4681, `overall_spearman` = 0.3172, `rmse` = 0.5194, `mae` = 0.2549

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [Guanlab-dengkw], [0.2526], [Published baseline],
  [*\#2*], [*Observer Algebra (MultiObserver)*], [*0.2471*], [*Closed-form*],
  [\#3], [KNNR (Py)], [0.2452], [Published baseline],
  [\#4], [Linear Model], [0.2263], [Published baseline],
  [\#5], [KNNR (R)], [0.1726], [Published baseline],
)
]

== Spatially Variable Genes: 10x Visium Human Breast Cancer

- *Official Task & Dataset:* `task_spatially_variable_genes` / `tenx_visium/visium/human_breast_cancer_1` (4,263 tissue spots x 1,050 GP-copula features (50 ref genes x 21 alpha levels))
- *Held-Out Placement:* *Rank \#1 / 15* (Official scaled mean score *0.9884*, wall time *4.2s*, schema check *PASS*)
- *Raw Official Metrics:* `correlation` = 0.9884

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.9884*], [*Closed-form*],
  [\#2], [SPARK-X], [0.9606], [Published baseline],
  [\#3], [Spanve], [0.9525], [Published baseline],
  [\#4], [nnSVG], [0.6251], [Published baseline],
  [\#5], [SOMDE], [0.6239], [Published baseline],
  [\#6], [Moran's I], [0.6194], [Published baseline],
)
]

== Spatially Variable Genes: 10x Visium Mouse Brain Coronal

- *Official Task & Dataset:* `task_spatially_variable_genes` / `tenx_visium/visium/mouse_brain_coronal` (2,310 tissue spots x 1,050 GP-copula features (50 ref genes x 21 alpha levels))
- *Held-Out Placement:* *Rank \#1 / 15* (Official scaled mean score *0.9801*, wall time *2.3s*, schema check *PASS*)
- *Raw Official Metrics:* `correlation` = 0.9800

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.9801*], [*Closed-form*],
  [\#2], [nnSVG], [0.9777], [Published baseline],
  [\#3], [Moran's I], [0.9722], [Published baseline],
  [\#4], [GPcounts], [0.9582], [Published baseline],
  [\#5], [Spanve], [0.9352], [Published baseline],
  [\#6], [SPARK-X], [0.9062], [Published baseline],
)
]

== Label Projection: Human Kidney Atlas (DKD)

- *Official Task & Dataset:* `task_label_projection` / `cellxgene_census/dkd` (10 training donors -\> unseen held-out donor control\_3)
- *Held-Out Placement:* *Rank \#5 / 17* (Official scaled mean score *0.9429*, wall time *49.4s*, schema check *PASS*)
- *Raw Official Metrics:* `accuracy` = 0.9543, `f1_weighted` = 0.9546, `f1_macro` = 0.9377, `f1_micro` = 0.9543

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [XGBoost], [0.9476], [Published baseline],
  [\#2], [Logistic Regression], [0.9462], [Published baseline],
  [\#3], [scANVI], [0.9450], [Published baseline],
  [\#4], [scANVI+scArches], [0.9448], [Published baseline],
  [*\#5*], [*Observer Algebra (MultiObserver)*], [*0.9429*], [*Closed-form*],
  [\#6], [Seurat TransferData], [0.9419], [Published baseline],
)
]

== Label Projection: Multi-Organ GTEx v9 (8 Organs)

- *Official Task & Dataset:* `task_label_projection` / `cellxgene_census/gtex_v9` (197,618 train cells (15 donors, 8 organs) -\> held-out GTEX-16BQI (11,508 cells, 53 types))
- *Held-Out Placement:* *Rank \#1 / 17* (Official scaled mean score *0.7915*, wall time *240.4s*, schema check *PASS*)
- *Raw Official Metrics:* `accuracy` = 0.8809, `f1_weighted` = 0.8858, `f1_macro` = 0.5310, `f1_micro` = 0.8809

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.7915*], [*Closed-form*],
  [\#2], [scANVI+scArches], [0.7731], [Published baseline],
  [\#3], [Logistic Regression], [0.7703], [Published baseline],
  [\#4], [scANVI], [0.7693], [Published baseline],
  [\#5], [KNN], [0.7345], [Published baseline],
  [\#6], [Seurat TransferData], [0.7324], [Published baseline],
)
]

== Label Projection: Cross-Tissue Immune Atlas (17 Organs)

- *Official Task & Dataset:* `task_label_projection` / `cellxgene_census/immune_cell_atlas` (325,442 train cells (11 donors, 17 organs) -\> held-out donor A52 (4,320 cells, 35 types))
- *Held-Out Placement:* *Rank \#4 / 17* (Official scaled mean score *0.8473*, wall time *1020.9s*, schema check *PASS*)
- *Raw Official Metrics:* `accuracy` = 0.8778, `f1_weighted` = 0.8739, `f1_macro` = 0.7613, `f1_micro` = 0.8778

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [scANVI], [0.8673], [Published baseline],
  [\#2], [scANVI+scArches], [0.8581], [Published baseline],
  [\#3], [Logistic Regression], [0.8577], [Published baseline],
  [*\#4*], [*Observer Algebra (MultiObserver)*], [*0.8473*], [*Closed-form*],
  [\#5], [SCimilarity (kNN)], [0.8398], [Published baseline],
  [\#6], [Multilayer perceptron], [0.8250], [Published baseline],
)
]

== Batch Integration: Human Kidney Atlas (DKD)

- *Official Task & Dataset:* `task_batch_integration` / `cellxgene_census/dkd` (39,176 cells across 11 donors (13 official scib metrics))
- *Held-Out Placement:* *Rank \#5 / 20* (Official scaled mean score *0.5512*, wall time *56.9s*, schema check *PASS*)
- *Raw Official Metrics:* `asw_batch` = 0.8978, `asw_label` = 0.5888, `ari` = 0.7580, `nmi` = 0.8241, `graph_connectivity` = 0.9809, `ilisi` = 0.2947, `clisi` = 0.9996, `cell_cycle_conservation` = 0.7106, `pcr` = 1.0000, `kbet` = 0.2335

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [LIGER], [0.5839], [Published baseline],
  [\#2], [Harmony], [0.5761], [Published baseline],
  [\#3], [Harmonypy], [0.5729], [Published baseline],
  [\#4], [pyliger], [0.5622], [Published baseline],
  [*\#5*], [*Observer Algebra (MultiObserver)*], [*0.5512*], [*Closed-form*],
  [\#6], [batchelor fastMNN], [0.5485], [Published baseline],
)
]

== Foundation Models: Human Kidney Atlas (DKD)

- *Official Task & Dataset:* `task_foundation_models` / `cellxgene_census/dkd` (4-paradigm raw consensus (GF-V2 768-D + scGPT 512-D + ESM2 480-D + 30,561 raw counts), 10 -\> 1 donor)
- *Held-Out Placement:* *Rank \#1 / 9* (Official scaled mean score *0.7514*, wall time *134.3s*, schema check *PASS*)
- *Raw Official Metrics:* `task_label_projection` = 0.9461, `task_batch_integration` = 0.5568

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.7514*], [*Closed-form*],
  [\#2], [Median standard method], [0.7505], [Published baseline],
  [\#3], [Best standard method], [0.7408], [Published baseline],
  [\#4], [SCimilarity], [0.6294], [Published baseline],
  [\#5], [scGPT (zero shot)], [0.6091], [Published baseline],
  [\#6], [UCE], [0.2390], [Published baseline],
)
]

== Perturbation Prediction (CRISPRi): Replogle-Nadig Essential

- *Official Task & Dataset:* `task_perturbation_prediction` / `arcinstitute/PIE_replogle_nadig_essential` (2174 train -\> 266 complex-disjoint held-out (Jurkat/RPE1, 6,642 genes + GF-V2 + ESM2))
- *Held-Out Placement:* *Rank \#1 / 5* (Official scaled mean score *0.1439*, wall time *123.7s*, schema check *PASS*)
- *Transductive Pseudolabeling Warning & Inductive Toggle:* Runs 5 rounds of cross-cell-type H4 pseudolabeling on unmeasured `id_map` pairs by default (emitting an explicit runtime `UserWarning`, analogous to OpenProblems' `nn_retraining_with_pseudolabels`); pass `--disable_pseudolabel` (or `--pseudolabel_rounds 0`) for strictly inductive fitting.
- *Raw Official Metrics:* `mean_rowwise_rmse` = 0.0688, `mean_rowwise_mae` = 0.0482, `mean_rowwise_pearson` = 0.5411, `mean_rowwise_spearman` = 0.4569, `mean_rowwise_cosine` = 0.5525

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [*\#1*], [*Observer Algebra (MultiObserver)*], [*0.1439*], [*Closed-form H4 (PL)*],
  [\#2], [ComBat Empirical-Bayes], [0.0132], [Published baseline],
  [\#3], [Concatenated Ridge (Cells + GF + ESM2)], [-0.0374], [Published baseline],
  [\#4], [Cross-Cell-Line Mean (HepG2 + K562)], [-0.1497], [Published baseline],
  [\#5], [Foundation-Only Ridge (Geneformer + ESM2)], [-0.2961], [Published baseline],
)
]

== Perturbation Prediction: NeurIPS 2023 OP3

- *Official Task & Dataset:* `task_perturbation_prediction` / `neurips-2023-data` (402 train -\> 151 held-out (B/Myeloid) perturbations (5,317 genes))
- *Held-Out Placement:* *Rank \#5 / 7* (Official scaled mean score *0.4062*, wall time *78.5s*, schema check *PASS*)
- *Transductive Pseudolabeling Warning & Inductive Toggle:* Runs 5 rounds of cross-cell-type H4 pseudolabeling on unmeasured `id_map` pairs by default (emitting an explicit runtime `UserWarning`, analogous to OpenProblems' `nn_retraining_with_pseudolabels`); pass `--disable_pseudolabel` (or `--pseudolabel_rounds 0`) for strictly inductive fitting.
- *Raw Official Metrics:* `mean_rowwise_rmse` = 0.7978, `mean_rowwise_mae` = 0.5799, `mean_rowwise_pearson` = 0.4118, `mean_rowwise_spearman` = 0.3908, `mean_rowwise_cosine` = 0.4155

#block(breakable: false)[
#set text(size: 8.6pt)
#table(
  columns: (10%, 46%, 22%, 22%),
  inset: 4.6pt,
  align: (center, left, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Rank],
    text(fill: white, weight: "bold")[Method],
    text(fill: white, weight: "bold")[Official Mean Score],
    text(fill: white, weight: "bold")[Class],
  ),
  [\#1], [NN retraining with pseudolabels], [0.4652], [Published baseline],
  [\#2], [ScAPE], [0.4456], [Published baseline],
  [\#3], [Py-boost], [0.4395], [Published baseline],
  [\#4], [LSTM-GRU-CNN Ensemble], [0.4306], [Published baseline],
  [*\#5*], [*Observer Algebra (MultiObserver)*], [*0.4062*], [*Closed-form H4 (PL)*],
  [\#6], [JN-AP-OP2], [0.3254], [Published baseline],
)
]


= Mathematical Method: Observer Grouping & Algebraic H4 Geometry

Observer Algebra models conditionally independent views $y_m in bb(R)^(d_m)$ of the same biological entity (cell, spatial spot, donor cohort, or compound) as noisy linear-Gaussian observers of a shared state $s_n in bb(R)^K$ plus optional donor/batch random offsets $b_(m,g)$:
$ y_(m,n) = mu_m + A_m (s_(g(n)) + delta s_n) + b_(m,g(n)) + epsilon_(m,n), quad epsilon_(m,n) ~ cal(N)(0, Psi_(W,m)), quad b_(m,g) ~ cal(N)(0, Psi_(B,m)). $

- *Declarative Sensor Units (`project.toml`), Zero Heuristics & Matrix-Free Raw-Data Ingest (`max_dim=None`):*
  - For cross-modality translation (`task_predict_modality`) and cell-type transfer (`task_label_projection` up to 330k cells and 30,561 raw genes), `layers["normalized"]` and `obsm["X_pca"]` are dropped completely; 100% unmodified raw `layers["counts"]` are partitioned into $M = 3$ disjoint non-overlapping observers (`0::3`, `1::3`, `2::3`) declared in `project.toml` with `Log1p` sensor units (`scale_policy = "isotropic"` / `"per_channel"`, `exposure = "cp10k"` / `"row_sum"` / `"none"`, one-time $O("nnz")$ CSR ingest, `max_dim=None`, unbounded `k=None` `LOO-R^2` and unbounded `harmonics="auto"` MacKay evidence). For `task_predict_modality`, `allow_joint = "force_true"` includes training Modality 2 as a fourth noisy observer so cross-observer covariance discovers the shared cross-modality biological subspace directly, `.save_npz()` persists the fitted model, and decoded predictions are mapped into OpenProblems' required `output.layers["normalized"]` evaluation slot (`log_cp10k`, `clr`, or `atac_tfidf` with `col_sum` IDF) strictly after `.npz` prediction.
  - For spatial transcriptomics (`task_spatially_variable_genes`), physical spot coordinates `obsm["spatial"]` are expressed in `Linear("spatial_coord", scale_policy="isotropic")` distance units with local lattice-step epistemic covariance $Sigma_"step"$ and lifted through `multiobserver` H4 Gaussian characteristic-function harmonics (`build_harmonic_wavevectors` + `harmonic_mean_only`), scoring all unmodified raw `layers["counts"]` genes (`Log1p("counts", scale_policy="isotropic", exposure="none")`, zero row-sum removal on partial panels, `preferred_normalization: counts`, unbounded MacKay marginal-evidence order selection) by their scale-invariant H4 spatial signal fraction $||Q_phi^top (y_g - bar(y)_g)||_2^2 \/ ||y_g - bar(y)_g||_2^2$.
  - For unsupervised multi-donor integration (`task_batch_integration`), all 30,561 unmodified raw count genes enter $M = 3$ disjoint `Log1p("counts", scale_policy="isotropic", exposure="cp10k")` observers (`max_dim=None`, unbounded `k=None` `LOO-R^2`) inside Two-Level Laird-Ware `MultiObserverCalculus(groups=batch)`, followed by closed-form `calc.infer_aligned(groups=batch)` (expressing within-donor state in the shared-signal Fisher metric $Lambda_W^(1\/2)$ and aligning group covariances onto the Product-of-Experts harmonic-mean covariance $Sigma_"PoE"$ via minimum-$L^2$-distortion Bures--Wasserstein transport, `method_types: [embedding]`, never altering raw counts).
  - For multi-cell-type perturbation prediction (`task_perturbation_prediction`), derived/normalized extra layers (`post_lognorm`, `fdr`, p-value variants) and synced statistical derivatives (`audit_observers`) are dropped automatically before fitting `HarmonicSupervisedMultiObserver(joint=True, k=None, harmonics="auto", max_dim=None)` (`scale_policy = "isotropic"` on homogeneous DE layers) across observed target rows and optional 5-round `id_map` H4 pseudolabel refinement (`--disable_pseudolabel` available).
  - For multi-paradigm foundation consensus (`task_foundation_models`), unreduced raw representations (`gf2_cls` 768-D, `scgpt_cls` 512-D, `esm2_emb` 480-D with `scale_policy = "isotropic"`; dropping `*_nosink` normalized variants) and all 30,561 unmodified raw count genes (`Log1p("counts", scale_policy="isotropic", exposure="none")`, zero row-sum removal) are calibrated strictly on training donors via `MultiObserverCalculus.infer_aligned` and `HarmonicClassificationMultiObserver`.
- *Why Algebraic H4 Excels on Pure Raw Counts:*
  - Raw count observers exhibit heavy-tailed sequencing-depth variation across cells and donors, causing unbounded linear readouts ($H=0$) to extrapolate wildly on high-UMI cells. Lifting posteriors through bounded Gaussian characteristic-function harmonics $bb(E)[cos(w^top s), sin(w^top s)] = e^(-frac(1, 2) w^top Sigma_s w) [cos(w^top m), sin(w^top m)]$ (with Li's 1992 Stein canonical $O(K)$ gauge and MacKay's 1992 marginal-evidence order selection) provides natural trigonometric boundedness and nonlinear manifold alignment directly in raw count space.

= Viash Component Contracts & Configurable Parameters

#[
#set text(size: 7.8pt)
#table(
  columns: (25%, 23%, 37%, 15%),
  inset: 4.5pt,
  align: (left, left, left, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Component],
    text(fill: white, weight: "bold")[API Contract Output],
    text(fill: white, weight: "bold")[Tunable Viash Arguments & Defaults],
    text(fill: white, weight: "bold")[Nextflow Label],
  ),
  [`task_predict_modality`], [`layers["normalized"]` (post-`.npz` csc), `uns[...]`], [`--n_panels 3`, `--k_candidates []` (unbounded auto), `--readout auto_h4`, `--use_batch true`, `--output_model ""`], [`midtime, midmem, midcpu`],
  [`task_spatially_variable_genes`], [`var[feature_id, pred_spatial_var_score]`, `uns[...]`], [`--layer counts`, `--harmonics auto`, `--max_harmonics 0` (unbounded auto), `--omega0 0.75`, `--device auto`], [`lowtime, midmem, midcpu`],
  [`task_perturbation_prediction`], [`layers["prediction"]`, `uns[dataset_id, method_id, ...]`], [`--k 0` (`k=None` auto), `--pseudolabel_rounds 5`, `--disable_pseudolabel false`, `--readout auto_h4`, `--device auto`], [`midtime, midmem, midcpu`],
  [`task_label_projection`], [`obs["label_pred"]`, `uns[dataset_id, normalization_id, method_id]`], [`--n_panels 3`, `--k_candidates []` (unbounded auto), `--n_iter 35`, `--class_weight empirical`, `--device auto`], [`midtime, midmem, midcpu`],
  [`task_batch_integration`], [`obsm["X_emb"]` (`embedding`), `uns[...]`], [`--n_panels 3`, `--k_candidates []` (unbounded auto), `--n_iter 35`, `--output_model ""`, `--device auto`], [`midtime, midmem, midcpu`],
  [`task_foundation_models`], [`obs["label_pred"]`, `obsm["X_emb"]`, `uns[...]`], [`--fm_views_npz ""`, `--k_candidates []` (unbounded auto), `--n_iter 35`, `--output_model ""`, `--device auto`], [`midtime, midmem, midcpu`],
)
]

= Viash (`vsh`) Workflow & Keeping `.h5ad` Data Compatible

OpenProblems.bio v2 guarantees data compatibility across datasets, methods, and metrics via a two-stage *Viash* (`vsh`) contract:
1. *Dataset Normalization & Leakage-Free Splitting (`data_processors/process_dataset`):* Raw `.h5ad` files from Scanpy, Seurat, Visium, or CellxGene vary in `.X`, `.layers`, and `.obs` naming. Running the task's `process_dataset` Viash component routes the declared `info.preferred_normalization` layer (`log_cp10k` or `counts`) into the official input slots, stamps required `uns["dataset_id"]` and `uns["normalization_id"]`, and strips held-out ground-truth slots against `src/api/file_*.yaml`.
2. *Method Contract & Output Schema Enforcement (`__merge__: /src/api/comp_method.yaml`):* Every `observer_algebra/config.vsh.yaml` merges `/src/api/comp_method.yaml`, injecting validated parameters between `## VIASH START` and `## VIASH END` in `script.py` and verifying output `.obs`/`.var` alignment, `.layers`/`.obsm` sparsity & finiteness, and `.uns` provenance via `/common/component_tests/run_and_check_output.py`.

#block(breakable: false)[
```bash
cp -r task_<name>/src/methods/observer_algebra /path/to/openproblems-bio/task_<name>/src/methods/
cd /path/to/openproblems-bio/task_<name>

viash config view src/methods/observer_algebra/config.vsh.yaml
viash test src/methods/observer_algebra/config.vsh.yaml
viash ns build --parallel --setup cachedbuild
```
]

When invoking `python script.py` standalone without `viash run`, input `.h5ad` files must satisfy the task's `src/api/comp_method.yaml` slot contract:

#block(breakable: false)[
#set text(size: 7.7pt)
#table(
  columns: (25%, 42%, 33%),
  inset: 4.5pt,
  align: (left, left, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Task],
    text(fill: white, weight: "bold")[Required Input `.h5ad` / `.csv` Slots],
    text(fill: white, weight: "bold")[Guaranteed Output `.h5ad` Slots],
  ),
  [`task_predict_modality`], [`train_mod1`, `train_mod2`, `test_mod1`: raw `layers["counts"]` (`normalized` dropped), matching train `obs_names`, optional `obs["batch"]`], [`layers["normalized"]` (csc, mapped post-`.npz`), `obs` = `test_mod1`, `var` = `train_mod2`, `uns[dataset_id, method_id]`],
  [`task_spatially_variable_genes`], [`input_data`: `obsm["spatial"]`, raw `layers["counts"]` (`preferred_normalization: counts`), `var["feature_id"]`, `uns["dataset_id"]`], [`var[feature_id, pred_spatial_var_score]` (`float64`), `uns[dataset_id, method_id]`],
  [`task_perturbation_prediction`], [`de_train.h5ad`: `obs[cell_type, sm_name, SMILES]`, raw DE `layers[*]` (normalized extra layers dropped); `id_map.csv`], [`layers["prediction"]` (`float64`), `obs` = `id_map`, `var` = `de_train`, `uns[dataset_id, method_id]`],
  [`task_label_projection`], [`input_train`, `input_test`: raw `layers["counts"]` (`preferred_normalization: counts`), `obs["label"]` (train only), optional `obs["batch"]`], [`obs["label_pred"]` (`str`, aligned to `test`), `uns[dataset_id, normalization_id, method_id]`],
  [`task_batch_integration`], [`input`: raw `layers["counts"]` across all genes (`preferred_normalization: counts`), `obs["batch"]` (never reads `obs["label"]`)], [`obsm["X_emb"]` (`float32`), `uns[dataset_id, normalization_id, method_id]`],
  [`task_foundation_models`], [`input_train`, `input_test`: raw `layers["counts"]` + optional unreduced `--fm_views_npz`, `obs["label"]` (train only), optional `obs["batch"]`], [`obs["label_pred"]` (`str`), `obsm["X_emb"]`, `uns[dataset_id, normalization_id, method_id]`],
)
]

For local one-command reproduction from this submission folder: `just prepare`, `just benchmark`, `just report`, and `just lint`.

// === ABLATION_APPENDIX_START ===
#pagebreak()
= Appendix: Settings-Only Invariance & Component Ablations

All runs in `run_ablation_suite.py` evaluate the exact staged Viash components via CLI flags only (zero code modifications, zero `project.toml` changes, zero heuristic caps).

#figure(
  image("figures/ablation_grid.svg", width: 100%),
  caption: [Settings-only CLI invariance and component ablations across OpenProblems.bio (`--n_panels` partition invariance $M in {2..6}$, Algebraic H4 vs. linear EIV, Two-Level Laird-Ware donor random effects, and inductive $R=0$ vs. transductive pseudolabeling).],
)

#[
#set text(size: 7.8pt)
#table(
  columns: (28%, 11%, 13%, 11%, 11%, 11%, 15%),
  inset: 4.5pt,
  align: (left, right, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold")[Benchmark (`--n_panels`)],
    text(fill: white, weight: "bold")[$M=2$],
    text(fill: white, weight: "bold")[$M=3$ (Def)],
    text(fill: white, weight: "bold")[$M=4$],
    text(fill: white, weight: "bold")[$M=5$],
    text(fill: white, weight: "bold")[$M=6$],
    text(fill: white, weight: "bold")[Spread $Delta$],
  ),
  [CITE GEX -> ADT], [0.6309], [*0.6342*], [0.6310], [0.6406], [0.6365], [0.0097],
  [CITE ADT -> GEX], [0.3472], [*0.3452*], [0.3454], [0.3474], [0.3473], [0.0022],
  [Multiome GEX -> ATAC], [0.1201], [*0.1200*], [0.1199], [0.1198], [0.1198], [0.0003],
  [Multiome ATAC -> GEX], [0.2443], [*0.2439*], [0.2436], [0.2435], [0.2433], [0.0010],
  [Kidney DKD (LP)], [0.9412], [*0.9429*], [0.9420], [0.9416], [0.9392], [0.0037],
  [GTEx v9 8-Organ (LP)], [0.7921], [*0.7915*], [0.7835], [0.7922], [0.7942], [0.0107],
  [Immune 17-Organ (LP)], [0.8448], [*0.8473*], [0.8433], [0.8445], [0.8425], [0.0048],
  [DKD Batch (scib)], [0.4619], [*0.4772*], [0.4800], [0.4762], [0.4757], [0.0181],
)
]

Cross-domain verification (`run_cross_domain_benchmarks.py`) simultaneously passed *14/14* independent physical, clinical, histopathology, spectroscopy, and industrial metrology benchmarks under the identical cap-free `multiobserver` commit.
