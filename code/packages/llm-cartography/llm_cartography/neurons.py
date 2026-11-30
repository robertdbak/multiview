"""Attributed MLP Neuron Mapping, Key-Value Unembedding Readouts, Functional Taxonomy,
and Cross-Architecture Universal Neuron Twins (`llm_cartography.neurons`).

Integrates established neuron-level mechanistic interpretability methods into `llm_cartography`
with explicit scholarly attribution:

- **Key-Value Memories & Vocabulary Unembedding Projection**:
  - Geva et al. (EMNLP 2021), *"Transformer Feed-Forward Layers Are Key-Value Memories"*.
  - Geva et al. (EMNLP 2022), *"Transformer Feed-Forward Layers Build Predictions by Promoting
    Concepts in the Vocabulary Space"* — projects outgoing FFN value vectors ``v_{l,j} = W_down[:, j]``
    through final normalization and ``W_U`` to inspect promoted and suppressed tokens.
- **Knowledge / Concept Neuron Attribution & Causal Knockout Validation**:
  - Dai et al. (ACL 2022), *"Knowledge Neurons in Pretrained Transformers"*.
  - Meng et al. (NeurIPS 2022), *"Locating and Editing Factual Associations in GPT (ROME)"*.
- **Max-Activating Input Contexts & Scalable Neuron Descriptions**:
  - Bills et al. (OpenAI 2023), *"Language Models Can Explain Neurons in Language Models"*.
  - Choi, Huang, Meng, Mok, Steinhardt & Schwettmann (Transluce 2024),
    *"Scaling Automatic Neuron Description"* (https://transluce.org).
- **Sparse Probing, Functional Taxonomy & Cross-Model Universal Neurons**:
  - Gurnee et al. (TMLR 2023), *"Finding Neurons in a Haystack: Case Studies with Sparse Probing"*.
  - Voita, Ferrando & Nalmpantis (ACL 2024 / arXiv:2309.04827),
    *"Neurons in Large Language Models: Dead, N-gram, Positional"*.
  - Gurnee et al. (TMLR 2024), *"Universal Neurons in GPT2 Language Models"* — correlates per-input
    neuron activations across distinct models (extended here across 3 distinct architecture families:
    ``Qwen3``, ``SmolLM``, and ``LiquidAI/LFM3``).
- **Output-Side Residual / Subspace Readouts & Open Neuron Dashboards**:
  - Ameisen, Lindsey, Olah, Batson et al. (Anthropic 2025),
    *"Circuit Tracing: Revealing Computational Graphs in Language Models"*.
  - Gurnee et al. (Anthropic 2026), *"J-lens"* / *"Returning to the Neuron Basis for Interpretability"*.
  - Lin et al., **Neuronpedia** (https://www.neuronpedia.org/neurons, ``Qwen-Scope``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

NEURON_ATTRIBUTION_REFERENCES: Dict[str, Dict[str, str]] = {
    "geva_2021_kv_memories": {
        "authors": "Mor Geva, Roei Schuster, Jonathan Berant, Omer Levy",
        "year": "2021",
        "venue": "EMNLP 2021",
        "title": "Transformer Feed-Forward Layers Are Key-Value Memories",
        "url": "https://aclanthology.org/2021.emnlp-main.446/",
        "role_in_cartography": "Models FFN gate/up projections as input-pattern keys and down_proj columns v_{l,j} as residual value vectors.",
    },
    "geva_2022_vocab_projection": {
        "authors": "Mor Geva, Avi Caciularu, Kevin Ro Wang, Yoav Goldberg",
        "year": "2022",
        "venue": "EMNLP 2022",
        "title": "Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space",
        "url": "https://aclanthology.org/2022.emnlp-main.3/",
        "role_in_cartography": "Projects value vectors v_{l,j} through final RMSNorm scale and unembedding W_U to read out promoted/suppressed vocabulary tokens.",
    },
    "dai_2022_knowledge_neurons": {
        "authors": "Damai Dai, Li Dong, Yaru Hao, Zhifang Sui, Baobao Chang, Furu Wei",
        "year": "2022",
        "venue": "ACL 2022",
        "title": "Knowledge Neurons in Pretrained Transformers",
        "url": "https://aclanthology.org/2022.acl-long.581/",
        "role_in_cartography": "Validates attributed specialist MLP neurons via causal zero-ablation against variance-matched active controls.",
    },
    "bills_2023_autointerp": {
        "authors": "Steven Bills, Nick Cammarata, Dan Mossing, Henk Tillman, Leo Gao, Gabriel Goh, Ilya Sutskever, Jan Leike, Jeff Wu, William Saunders",
        "year": "2023",
        "venue": "OpenAI Research",
        "title": "Language Models Can Explain Neurons in Language Models",
        "url": "https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html",
        "role_in_cartography": "Extracts top-activating token spans across multi-domain corpora to summarize each neuron's firing trigger.",
    },
    "gurnee_2023_sparse_haystack": {
        "authors": "Wes Gurnee, Neel Nanda, Matthew Pauly, Katherine Harvey, Dmitrii Troitskii, Dimitris Bertsimas",
        "year": "2023",
        "venue": "TMLR 2023",
        "title": "Finding Neurons in a Haystack: Case Studies with Sparse Probing",
        "url": "https://arxiv.org/abs/2305.01610",
        "role_in_cartography": "Quantifies top-k neuron write concentration (k=1, 5, 16) vs. distributed superposition across depth.",
    },
    "voita_2023_neuron_taxonomy": {
        "authors": "Elena Voita, Javier Ferrando, Christoforos Nalmpantis",
        "year": "2024",
        "venue": "ACL 2024 (arXiv:2309.04827)",
        "title": "Neurons in Large Language Models: Dead, N-gram, Positional",
        "url": "https://arxiv.org/abs/2309.04827",
        "role_in_cartography": "Classifies FFN units into dead/dormant, positional/length-locked, sparse monosemantic specialists, and dense hubs.",
    },
    "gurnee_2024_universal_neurons": {
        "authors": "Wes Gurnee, Theo Horsley, Zifan Carl Guo, Tara Rezaei Kheirkhah, Qinyi Sun, Will Hathaway, Neel Nanda, Dimitris Bertsimas",
        "year": "2024",
        "venue": "TMLR 2024",
        "title": "Universal Neurons in GPT2 Language Models",
        "url": "https://arxiv.org/abs/2401.12181",
        "role_in_cartography": "Identifies cross-model Universal Neuron twins via pairwise max Pearson activation correlation across Qwen3, SmolLM, and LFM3.",
    },
    "choi_2024_transluce": {
        "authors": "Dami Choi, Vincent Huang, Kevin Meng, Johnson Mok, Jacob Steinhardt, Sarah Schwettmann",
        "year": "2024",
        "venue": "Transluce Technical Report",
        "title": "Scaling Automatic Neuron Description",
        "url": "https://transluce.org/neuron-descriptions",
        "role_in_cartography": "Pairs input-side firing descriptions with output-side subspace/vocabulary readouts in native neuron bases.",
    },
    "ameisen_2025_and_jlens": {
        "authors": "Emmanuel Ameisen, Jack Lindsey, Chris Olah, Joshua Batson et al. / Wes Gurnee et al.",
        "year": "2025-2026",
        "venue": "Transformer Circuits / Anthropic",
        "title": "Circuit Tracing & Returning to the Neuron Basis (J-lens Output Readouts)",
        "url": "https://transformer-circuits.pub/2025/attribution-graphs/methods.html",
        "role_in_cartography": "Combines neuron activation variance with output write projections U_s^T v_{l,j} onto canonical Stiefel subspaces.",
    },
    "neuronpedia_hub": {
        "authors": "Johnny Lin et al.",
        "year": "2024-2026",
        "venue": "Open Interpretability Platform",
        "title": "Neuronpedia: Open MLP Neurons, Qwen-Scope SAEs & Transcoders",
        "url": "https://www.neuronpedia.org/neurons",
        "role_in_cartography": "Community reference hub for browsing native MLP neurons and Qwen-Scope sparse dictionaries.",
    },
}


def find_block_down_proj(blk: Any, d_hid: int) -> Tuple[Optional[Any], str]:
    """Locates the FFN / SwiGLU value-matrix projection (`d_ff -> d_hid`, Geva et al. 2021)
    across Qwen, SmolLM, Llama, and Liquid LFM3 blocks.
    """
    import torch.nn as nn

    for sub_attr in ("mlp", "feed_forward", "ffn"):
        sub = getattr(blk, sub_attr, None)
        if sub is None:
            continue
        for lin_nm in ("down_proj", "w2", "fc2", "c_proj", "wo"):
            mod = getattr(sub, lin_nm, None)
            if isinstance(mod, nn.Linear) and int(mod.out_features) == d_hid:
                return mod, f"{sub_attr}.{lin_nm}"
        for cname, cmod in sub.named_children():
            if isinstance(cmod, nn.Linear) and int(cmod.out_features) == d_hid and int(cmod.in_features) >= d_hid:
                return cmod, f"{sub_attr}.{cname}"
    return None, ""


def extract_final_norm_and_unembed(mdl: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts final RMSNorm/LayerNorm scale ``gamma`` ``(d_hid,)`` and unembedding matrix ``W_U``
    ``(vocab, d_hid)`` for Geva et al. (2022) vocabulary-space value-vector projection.
    """
    bb = getattr(mdl, "model", mdl)
    d_hid = int(getattr(mdl.config, "hidden_size", 1024))
    gamma = np.ones(d_hid, dtype=np.float32)
    for nm in ("norm", "final_layernorm", "ln_f", "embedding_norm"):
        nmod = getattr(bb, nm, None)
        if nmod is not None and hasattr(nmod, "weight") and nmod.weight is not None:
            w = nmod.weight.detach().float().cpu().numpy().reshape(-1)
            if w.shape[0] == d_hid:
                gamma = w
                break

    lm_head = getattr(mdl, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight is not None:
        W_U = lm_head.weight.detach().float().cpu().numpy()
    else:
        emb = mdl.get_input_embeddings()
        W_U = emb.weight.detach().float().cpu().numpy()
    return gamma, W_U


def compute_geva_value_vocab_readout(
    value_vecs: np.ndarray,
    gamma_final: np.ndarray,
    W_U: np.ndarray,
    tokenizer: Any,
    *,
    top_k: int = 5,
) -> List[Dict[str, List[str]]]:
    """Geva et al. (EMNLP 2022) vocabulary-space readout of MLP value vectors ``v_{l,j}``:
    ``logits_{l,j} = W_U @ ((gamma_final * v_{l,j}) / ||v_{l,j}||_2)``.

    Returns clean printable ``promoted_tokens`` and ``suppressed_tokens`` for each row of ``value_vecs``.
    """
    if value_vecs.ndim == 1:
        value_vecs = value_vecs[None, :]
    norms = np.linalg.norm(value_vecs, axis=-1, keepdims=True)
    v_unit = value_vecs / np.maximum(norms, 1e-8)
    scaled = (v_unit * gamma_final[None, :]).astype(np.float32)  # (M, d_hid)
    logits = scaled @ W_U.T  # (M, vocab)

    def _clean_tok(tid: int) -> str:
        try:
            s = tokenizer.decode([int(tid)], skip_special_tokens=False)
        except Exception:
            s = str(tid)
        s = s.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t").strip()
        if not s:
            return "<ws>"
        # Filter unreadable replacement chars
        if "\ufffd" in s:
            return ""
        return s[:22]

    out: List[Dict[str, List[str]]] = []
    scan_k = min(max(top_k * 5, 24), logits.shape[1])
    for row in logits:
        hi_idx = np.argpartition(row, -scan_k)[-scan_k:]
        hi_idx = hi_idx[np.argsort(row[hi_idx])[::-1]]
        lo_idx = np.argpartition(row, scan_k)[:scan_k]
        lo_idx = lo_idx[np.argsort(row[lo_idx])]

        prom: List[str] = []
        seen_p = set()
        for idx in hi_idx:
            t = _clean_tok(int(idx))
            if t and not (t.startswith("<|") and t.endswith("|>")) and t.lower() not in seen_p:
                seen_p.add(t.lower())
                prom.append(t)
                if len(prom) >= top_k:
                    break

        supp: List[str] = []
        seen_s = set()
        for idx in lo_idx:
            t = _clean_tok(int(idx))
            if t and not (t.startswith("<|") and t.endswith("|>")) and t.lower() not in seen_s:
                seen_s.add(t.lower())
                supp.append(t)
                if len(supp) >= top_k:
                    break

        out.append({"promoted_tokens": prom, "suppressed_tokens": supp})
    return out


def summarize_voita_neuron_taxonomy(
    act_by_block: Dict[int, np.ndarray],
    seq_lengths: Sequence[int],
) -> Dict[str, Any]:
    """Voita et al. (2023) & Gurnee et al. (2023) population-level neuron taxonomy across layers:
    quantifies dead/dormant neurons, length/positional correlation ``R^2(pos -> a_{l,j})``, and
    high-kurtosis sparse ``haystack`` specialists across model depth.
    """
    pos_vec = np.asarray(seq_lengths, dtype=np.float64)
    pos_c = pos_vec - np.mean(pos_vec)
    pos_ss = max(float(np.sum(pos_c ** 2)), 1e-12)

    per_layer: List[Dict[str, Any]] = []
    tot_neurons = 0
    tot_dead = 0
    tot_pos = 0
    tot_sparse = 0

    for bi in sorted(act_by_block.keys()):
        A = act_by_block[bi].astype(np.float64)  # (N, d_ff)
        d_ff = A.shape[1]
        max_abs = np.max(np.abs(A), axis=0)
        dead_mask = max_abs < 1e-5

        Ac = A - np.mean(A, axis=0, keepdims=True)
        var_j = np.mean(Ac ** 2, axis=0)
        # Positional R^2 (Voita et al. 2023)
        cov_pos = (pos_c @ Ac) / max(len(pos_c), 1)
        r2_pos = (cov_pos ** 2) / np.maximum((pos_ss / max(len(pos_c), 1)) * var_j, 1e-18)
        pos_mask = (~dead_mask) & (r2_pos >= 0.20)

        # Excess kurtosis / sparse haystack specialist index (Gurnee et al. 2023)
        m4 = np.mean(Ac ** 4, axis=0)
        kurt = m4 / np.maximum(var_j ** 2, 1e-24) - 3.0
        sparse_mask = (~dead_mask) & (~pos_mask) & (kurt >= 12.0)

        n_dead = int(np.sum(dead_mask))
        n_pos = int(np.sum(pos_mask))
        n_sp = int(np.sum(sparse_mask))
        tot_neurons += d_ff
        tot_dead += n_dead
        tot_pos += n_pos
        tot_sparse += n_sp

        per_layer.append(
            {
                "block": int(bi),
                "d_ff": int(d_ff),
                "dead_frac": round(n_dead / d_ff, 4),
                "positional_frac": round(n_pos / d_ff, 4),
                "sparse_specialist_frac": round(n_sp / d_ff, 4),
                "median_kurtosis": round(float(np.median(kurt[~dead_mask])) if np.any(~dead_mask) else 0.0, 2),
            }
        )

    denom = max(tot_neurons, 1)
    return {
        "total_neurons": int(tot_neurons),
        "dead_frac": round(tot_dead / denom, 4),
        "positional_frac": round(tot_pos / denom, 4),
        "sparse_specialist_frac": round(tot_sparse / denom, 4),
        "dense_polysemantic_frac": round(max(0.0, 1.0 - (tot_dead + tot_pos + tot_sparse) / denom), 4),
        "layer_profile": per_layer,
    }


def classify_single_neuron_role(
    act_trace: np.ndarray,
    seq_lengths: Sequence[int],
    hub_space_count: int = 0,
) -> Tuple[str, float, float]:
    """Classifies an individual neuron ``(l, j)`` following Voita et al. (2023) and Gurnee et al. (2023).

    Returns ``(role_label, kurtosis, pos_r2)``.
    """
    a = act_trace.astype(np.float64)
    if float(np.max(np.abs(a))) < 1e-5:
        return "dead_dormant", 0.0, 0.0
    ac = a - float(np.mean(a))
    var = max(float(np.mean(ac ** 2)), 1e-18)
    kurt = float(np.mean(ac ** 4) / (var ** 2) - 3.0)
    pos = np.asarray(seq_lengths, dtype=np.float64)
    pc = pos - float(np.mean(pos))
    pos_var = max(float(np.mean(pc ** 2)), 1e-12)
    pos_r2 = float(((np.mean(pc * ac)) ** 2) / (pos_var * var))

    if pos_r2 >= 0.20:
        role = "positional_carrier"
    elif hub_space_count >= 3:
        role = "multi_space_hub"
    elif kurt >= 12.0:
        role = "sparse_specialist"
    else:
        role = "contextual_key_value"
    return role, round(kurt, 2), round(pos_r2, 3)


def find_gurnee_universal_neuron_twins(
    src_traces: np.ndarray,
    dst_act_by_block: Dict[int, np.ndarray],
    *,
    n_perm_null: int = 8,
    seed: int = 20261130,
) -> Tuple[List[Dict[str, Any]], float]:
    """Gurnee et al. (TMLR 2024) cross-model Universal Neuron twin search, generalized across
    distinct architecture families!

    Given ``src_traces`` ``(M_src, N_texts)`` on the shared ``N_texts`` multi-domain corpus and
    ``dst_act_by_block`` ``{block_idx: (N_texts, d_ff_dst)}``, computes winsorized multi-passage
    Pearson correlation ``max_{(l', j')} |r_win(a_src, a_dst)|`` across all multi-context active
    neurons in ``dst_model`` (clipping ``|z| <= 3.5`` and requiring ``>= 12`` active passages with
    ``|z| > 0.75`` so single-document 1-hot spikes cannot collide; Gurnee et al., 2024 Sec. 2.2),
    alongside an empirical row-permutation family-wise 99th-percentile null threshold.
    """
    if src_traces.ndim == 1:
        src_traces = src_traces[None, :]
    M_src, N = src_traces.shape
    min_support = max(6, min(12, N // 16))

    def _winsorized_zscore_rows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xf = X.astype(np.float32)
        Xc = Xf - np.mean(Xf, axis=1, keepdims=True)
        sd0 = np.sqrt(np.mean(Xc ** 2, axis=1, keepdims=True))
        Z0 = Xc / np.maximum(sd0, 1e-6)
        # Require multi-passage support (>= min_support passages with |z| > 0.75) to reject 1-hot spikes
        support = np.sum(np.abs(Z0) > 0.75, axis=1)
        # Winsorize at +/-3.5 sigma so no single outlier text can contribute > 4.4% of correlation
        Zw = np.clip(Z0, -3.5, 3.5)
        Zw = Zw - np.mean(Zw, axis=1, keepdims=True)
        sdw = np.sqrt(np.mean(Zw ** 2, axis=1, keepdims=True))
        valid = (sd0[:, 0] > 1e-6) & (sdw[:, 0] > 1e-6) & (support >= min_support)
        Z_out = Zw / np.maximum(sdw, 1e-6)
        Z_out[~valid] = 0.0
        return Z_out, valid

    Z_src, src_valid = _winsorized_zscore_rows(src_traces)  # (M_src, N)

    best_r = np.zeros(M_src, dtype=np.float32)
    best_signed_r = np.zeros(M_src, dtype=np.float32)
    best_blk = np.zeros(M_src, dtype=np.int32)
    best_idx = np.zeros(M_src, dtype=np.int32)

    rng = np.random.default_rng(seed)
    perm_Z = []
    valid_src_rows = Z_src[src_valid]
    if n_perm_null > 0 and len(valid_src_rows) > 0:
        sample_rows = valid_src_rows[: min(len(valid_src_rows), 32)]
        for _ in range(n_perm_null):
            perm_idx = rng.permutation(N)
            perm_Z.append(sample_rows[:, perm_idx])
    null_maxes = [np.zeros(pz.shape[0], dtype=np.float32) for pz in perm_Z]

    inv_N = np.float32(1.0 / max(N, 1))
    for bi in sorted(dst_act_by_block.keys()):
        A_dst = dst_act_by_block[bi]  # (N, d_ff)
        Z_dst, valid_dst = _winsorized_zscore_rows(A_dst.T)  # (d_ff, N)
        if not np.any(valid_dst):
            continue
        corr = (Z_src @ Z_dst.T) * inv_N  # (M_src, d_ff)
        abs_corr = np.abs(corr)
        loc_j = np.argmax(abs_corr, axis=1)
        loc_abs = abs_corr[np.arange(M_src), loc_j]
        improved = loc_abs > best_r
        best_r[improved] = loc_abs[improved]
        best_signed_r[improved] = corr[np.arange(M_src)[improved], loc_j[improved]]
        best_blk[improved] = int(bi)
        best_idx[improved] = loc_j[improved]

        for pi, pz in enumerate(perm_Z):
            p_abs = np.max(np.abs((pz @ Z_dst.T) * inv_N), axis=1)
            null_maxes[pi] = np.maximum(null_maxes[pi], p_abs)

    if null_maxes:
        all_null = np.concatenate(null_maxes)
        fwer_99_thresh = float(np.quantile(all_null, 0.99))
    else:
        fwer_99_thresh = 0.35

    twins: List[Dict[str, Any]] = []
    for mi in range(M_src):
        bi_t = int(best_blk[mi])
        ji_t = int(best_idx[mi])
        r_abs = float(best_r[mi])
        twins.append(
            {
                "twin_neuron": f"L{bi_t}.N{ji_t:04d}",
                "block": bi_t,
                "idx": ji_t,
                "pearson_r": round(float(best_signed_r[mi]), 4),
                "abs_r": round(r_abs, 4),
                "is_universal_above_fwer99": bool(bool(src_valid[mi]) and r_abs > max(fwer_99_thresh, 0.40)),
            }
        )
    return twins, round(fwer_99_thresh, 4)
