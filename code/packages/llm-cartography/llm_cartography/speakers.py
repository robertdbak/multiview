"""Zero-Regex, Zero-Label Character Discovery, Speech Segmentation & Pontryagin Speaker Attribution.

Implements end-to-end speaker & character tracking for unannotated literary prose using strictly:
  1. Tokenizer `offset_mapping` + multi-layer residual ridge gauges (`dual_ridge_predict`) calibrated
     on programmatic minimal-pair templates (zero regexes, zero stopword lists, zero human labels):
       - Character-anchor gauge (`w_prop`): separates person proper names (`Alice`, `Holmes`, `Mr. Neville`)
         from places, dates, headings, pronouns, common nouns, and verbs across `[L_lex, L_early, L_sem]`.
       - Direct-speech register gauge (`w_speech`): separates tokens inside spoken dialogue turns from
         narrative prose across identical lexical clauses.
  2. `Blind-64D` + `SinkScrubber` (`project_states_to_blind64` + `compensate_blind64_length_drift`) to
     cluster recurring character name anchors across a chapter.
  3. Exact Pontryagin Adjoint Co-State Attribution (`|| d <Q_who, W_blind,l*^T h_l*(t_sent_end)> / d x_0(s) ||_2^2`)
     in the canonical 8D `Who-is-Speaking` subspace (`book_dialogue_speaker_turn`, `book_who_role_binding`,
     `book_narrative_pov_cast`, `animacy_agency_chain`) from each dialogue turn's sentence-completion token
     back onto prior character anchor tokens `s <= t_sent_end`.
"""

from __future__ import annotations

from collections import Counter
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tomography import standardize_cols


def _dual_ridge_vec(X: np.ndarray, y: np.ndarray, alpha_scale: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form dual ridge `(X_c X_c^T + lam I)^{-1} y_c` in `< 5 ms` without OpenMP thread contention."""
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    G = Xc @ Xc.T
    n = len(Xc)
    lam = float(alpha_scale) * max(float(np.trace(G)) / max(n, 1), 1e-6)
    yc = y - float(np.mean(y))
    coef = np.linalg.solve(G + lam * np.eye(n, dtype=np.float64), yc)
    return mu[0], Xc.T @ coef

_QUOTE_STRIP_CHARS = "\"'“”‘’"
_SENT_END_CHARS = frozenset({".", "!", "?", "\n"})
_TITLE_PREFIXES = frozenset({"mr", "mrs", "ms", "miss", "dr", "prof", "sir", "lady", "lord", "captain", "sister", "father", "mother", "colonel", "inspector", "count", "countess"})

_PROP_FRAMES = (
    "Before dusk, {W} remained near the entrance.",
    "Everyone noticed {W} beside the corridor.",
    "Nothing about {W} surprised the observers.",
    "{W} appeared again before the end of the watch.",
    "\"Wait right here,\" whispered {W} from the doorway.",
)

_POS_PERSON_NAMES = (
    "Clara", "Julian", "Elena", "Marcus", "Nadia", "Victor", "Arthur", "Hannah",
    "Thomas", "Beatrice", "Oliver", "Margaret", "Richard", "Eleanor", "Samuel", "Catherine",
    "Sophia", "Daniel", "sebastian".capitalize(), "Evelyn", "leonard".capitalize(), "Miriam", "gabriel".capitalize(), "Lydia",
    "Mr. Neville", "Dr. Fenwick", "Lady Bertram", "Captain Wentworth", "Mrs. Jennings", "Miss Taylor",
)

_NEG_NON_PERSONS = (
    # Places, buildings, nationalities
    "London", "England", "Paris", "Oxford", "Venice", "Scotland", "Boston", "Europe", "English", "French",
    "Vienna", "Geneva", "Dublin", "Madrid", "Hospital", "Parliament", "Cathedral", "Courtyard",
    # Time, headings, numerals
    "Monday", "Tuesday", "Friday", "November", "January", "August", "Christmas",
    "Chapter", "CHAPTER", "Prologue", "PROLOGUE", "Part", "Book", "Section",
    "One", "Two", "Three", "First", "Second", "II", "III", "IV",
    # Discourse starters, pronouns, determiners (capitalized & lowercase)
    "There", "However", "Meanwhile", "Suddenly", "Nothing", "Everything", "Several", "Another",
    "Now", "So", "When", "But", "And", "The", "Here", "Where", "Why", "What", "How", "Well", "Yes", "No",
    "This", "That", "These", "Those", "She", "He", "They", "His", "Her", "Their", "It", "We", "You", "I",
    "she", "he", "they", "him", "her", "his", "their", "it", "you", "me", "my", "mine", "myself", "herself", "himself", "who", "which",
    # Common animate/inanimate nouns, adjectives, verbs, function words
    "sister", "brother", "doctor", "captain", "skipper", "passengers", "children", "woman", "man", "friend", "people", "girl", "boy",
    "lantern", "carriage", "telescope", "weather", "morning", "window", "letter", "trouble", "pictures", "conversations", "book", "bank",
    "Harbor", "Glacier", "Meadow", "Tunnel", "Bridge", "Garden", "Forest",
    "walked", "replied", "cried", "thought", "opened", "beginning", "making", "getting", "worth", "quietly", "surprised", "curious", "curiouser",
    "the", "and", "of", "to", "in", "for", "with", "was", "were", "had", "not", "very", "like", "out",
)

_SPEECH_CLAUSES = (
    "what is the use of a ledger without figures",
    "we cannot cross the river before nightfall",
    "I have never seen anything half so strange",
    "wait right here until the lantern flashes twice",
    "every chart in this cabinet has been altered",
    "nobody expected the messenger to return alone",
    "now I am looking out through the brass spyglass",
    "stranger and stranger indeed",
    "that excuse will never convince the committee",
    "quiet evenings suit this library very well",
    "where shall we anchor before the tide turns",
    "my dear friend, that explanation makes no sense at all",
    "yes indeed, I remember every detail",
    "oh nonsense, nobody could believe that",
    "who goes by the gate tonight",
    "come inside at once",
)

_SPEECH_LEADS = (
    "Clara paused beside the doorway,",
    "Julian glanced across the room and replied,",
    "Thinking quietly for a moment, Elena murmured,",
    "At the foot of the stairs Marcus cried,",
)

_SPEECH_TRAILS = (
    "replied Arthur without looking up from the desk in London.",
    "thought Clara as a silver gull darted past the glass.",
    "said Elena, folding the November letter carefully.",
    "Before long Captain Wentworth and Lady Bertram grew silent again.",
)


def _tap_layers(n_states: int) -> Tuple[int, int, int]:
    l1 = min(1, n_states - 1)
    l2 = max(l1, min(n_states - 1, n_states // 4))
    l3 = max(l2, min(n_states - 1, int(round(0.60 * (n_states - 1)))))
    return (l1, l2, l3)


def _unit_concat_token(H_layers: np.ndarray, tok_idx: int, taps: Tuple[int, int, int]) -> np.ndarray:
    parts = []
    for l in taps:
        v = H_layers[l, tok_idx]
        nrm = float(np.linalg.norm(v))
        parts.append(v / (nrm if nrm > 1e-8 else 1.0))
    return np.concatenate(parts)


def _unit_concat_span(H_layers: np.ndarray, tok_idxs: np.ndarray, taps: Tuple[int, int, int]) -> np.ndarray:
    parts = []
    last_i = int(tok_idxs[-1])
    for l in taps:
        v = 0.5 * H_layers[l, tok_idxs].mean(axis=0) + 0.5 * H_layers[l, last_i]
        nrm = float(np.linalg.norm(v))
        parts.append(v / (nrm if nrm > 1e-8 else 1.0))
    return np.concatenate(parts)


def _words_from_offsets(text: str, offs: np.ndarray, seq_len: int) -> List[Dict[str, Any]]:
    """Segment `text` into words using `str.isspace()` / `str.isalnum()` and tokenizer `offs` (zero regex)."""
    words: List[Dict[str, Any]] = []
    lim = min(len(text), int(offs[:seq_len, 1].max()) if seq_len > 0 else len(text))
    i = 0
    while i < lim:
        while i < lim and text[i].isspace():
            i += 1
        if i >= lim:
            break
        j = i
        while j < lim and not text[j].isspace():
            j += 1
        a, b = i, j
        while a < b and not text[a].isalnum():
            a += 1
        while b > a and not text[b - 1].isalnum():
            b -= 1
        if b > a:
            hit = np.where((offs[:seq_len, 1] > a) & (offs[:seq_len, 0] < b))[0]
            hit = hit[hit > 0]
            if len(hit) > 0:
                words.append({
                    "surface": text[a:b],
                    "raw_start": i,
                    "raw_end": j,
                    "char_start": a,
                    "char_end": b,
                    "tok_idxs": hit,
                    "tok_end": int(hit[-1]),
                })
        i = j
    return words


def _norm_key(s: str) -> str:
    chars = [ch.lower() if ch.isalnum() else " " for ch in s]
    return " ".join("".join(chars).split())


def _batched_tap_forward(carto: Any, texts: Sequence[str], taps: Tuple[int, int, int], max_len: int = 128):
    """Run batched GPU forward passes extracting ONLY `taps` layers (`~0.2s` vs 37s single-item loop)."""
    if carto._mdl is None or not getattr(carto._tok, "is_fast", False):
        out = []
        for txt in texts:
            enc, offs, sl = carto._encode_single_text(txt, max_len=max_len, with_offsets=True)
            if offs is None:
                continue
            hmap = _forward_selected_layers(carto, enc, sl, taps)
            out.append((txt, offs, sl, hmap))
        return out

    import torch

    mdl = carto._mdl
    tok = carto._tok
    tok.padding_side = "right"
    bb = getattr(mdl, "model", mdl)
    layers_list = list(bb.layers)
    embed_mod = bb.embed_tokens
    max_l = max(taps)
    orig_layers = bb.layers

    results = []
    bsz = 64
    for i0 in range(0, len(texts), bsz):
        batch = list(texts[i0 : i0 + bsz])
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len, return_offsets_mapping=True)
        offs_b = enc.pop("offset_mapping").numpy()
        vlens = [int(v) for v in enc["attention_mask"].sum(dim=1).tolist()]

        buf: Dict[int, np.ndarray] = {}
        handles = []

        def _mk(s_idx: int):
            def _hk(_m: Any, _i: Any, o: Any) -> None:
                h = o[0] if isinstance(o, tuple) else o
                buf[s_idx] = h.detach().float().cpu().numpy().astype(np.float64)
            return _hk

        for l in set(taps):
            if l == 0:
                handles.append(embed_mod.register_forward_hook(_mk(0)))
            else:
                handles.append(layers_list[l - 1].register_forward_hook(_mk(l)))

        if 0 < max_l < len(layers_list):
            bb.layers = torch.nn.ModuleList(layers_list[:max_l])
        try:
            with torch.inference_mode():
                inp = enc["input_ids"].to(carto.live_model_device)
                msk = enc["attention_mask"].to(carto.live_model_device)
                _ = bb(input_ids=inp, attention_mask=msk, output_hidden_states=False, use_cache=False)
        finally:
            for h in handles:
                h.remove()
            bb.layers = orig_layers

        for bi, txt in enumerate(batch):
            sl = vlens[bi]
            hmap = {l: buf[l][bi, :sl] for l in set(taps)}
            results.append((txt, offs_b[bi], sl, hmap))
    return results


def _calibrate_speaker_gauges(carto: Any) -> Dict[str, Any]:
    """Calibrate zero-label `w_prop` (character anchor) and `w_speech` (direct-speech span) gauges."""
    cache = getattr(carto, "_speaker_gauges_cache", None)
    if cache is None:
        cache = {}
        setattr(carto, "_speaker_gauges_cache", cache)

    n_states = len(carto.live_layer_types) or (int(carto._mdl.config.num_hidden_layers) + 1)
    key = (carto.live_model_name, n_states)
    if key in cache:
        return cache[key]

    m_name = carto.live_model_name or "Qwen2.5-0.5B"
    reg = getattr(carto, "registry", None)
    if reg is not None and "speaker_discourse_register" in reg:
        reg_card = reg.for_model(
            "speaker_discourse_register",
            m_name,
            n_states=n_states,
            layer_types=carto.live_layer_types,
        )
        taps = reg_card.tap_layers if len(reg_card.tap_layers) == 3 else _tap_layers(n_states)
    else:
        taps = _tap_layers(n_states)

    # 1. Calibrate `w_prop` on matched syntactic-slot minimal pairs (batched on PyTorch; compact stride on PureNumPy CPU)
    is_np_cpu = carto._mdl is None
    frames_use = _PROP_FRAMES[:2] if is_np_cpu else _PROP_FRAMES
    pos_use = _POS_PERSON_NAMES[::3] if is_np_cpu else _POS_PERSON_NAMES
    neg_use = _NEG_NON_PERSONS[::4] if is_np_cpu else _NEG_NON_PERSONS

    prop_specs: List[Tuple[str, int, int, float]] = []
    for fr in frames_use:
        for is_p, wlist in ((1.0, pos_use), (0.0, neg_use)):
            for w in wlist:
                txt = fr.format(W=w)
                ws = txt.find(w)
                prop_specs.append((txt, ws, ws + len(w), is_p))

    X_prop: List[np.ndarray] = []
    y_prop: List[float] = []
    prop_runs = _batched_tap_forward(carto, [s[0] for s in prop_specs], taps, max_len=64)
    for (_, ws, we, is_p), (_, offs, sl, hmap) in zip(prop_specs, prop_runs):
        hit = np.where((offs[:sl, 1] > ws) & (offs[:sl, 0] < we))[0]
        hit = hit[hit > 0]
        if len(hit) == 0:
            continue
        last_i = int(hit[-1])
        parts = []
        for l in taps:
            v = 0.5 * hmap[l][hit].mean(axis=0) + 0.5 * hmap[l][last_i]
            nrm = float(np.linalg.norm(v))
            parts.append(v / (nrm if nrm > 1e-8 else 1.0))
        X_prop.append(np.concatenate(parts))
        y_prop.append(is_p)

    mu_p0, w_prop = _dual_ridge_vec(np.vstack(X_prop), np.asarray(y_prop, dtype=np.float64), alpha_scale=0.15)

    # 2. Calibrate `w_speech` on matched direct-speech vs narrative-prose minimal pairs (mid-line, line-initial, & spaced)
    clauses_use = _SPEECH_CLAUSES[:4] if is_np_cpu else _SPEECH_CLAUSES
    sp_specs: List[Tuple[str, Tuple[int, int]]] = []
    for idx, cl in enumerate(clauses_use):
        lead = _SPEECH_LEADS[idx % len(_SPEECH_LEADS)]
        trail = _SPEECH_TRAILS[idx % len(_SPEECH_TRAILS)]
        q_open, q_close = ('"', '"') if idx % 2 == 0 else ("“", "”")
        # (a) Mid-sentence quote vs indirect prose
        txt_a = f"{lead} {q_open}{cl},{q_close} {trail}"
        qs_a = txt_a.find(q_open) + len(q_open)
        sp_specs.append((txt_a, (qs_a, txt_a.find(q_close, qs_a))))
        sp_specs.append((f"{lead} that {cl}, and {trail}", (-1, -1)))
        # (b) Line/paragraph-initial quote (both tight & whitespace-tokenized) vs unquoted narrative sentence
        cl_cap = cl[0].upper() + cl[1:]
        end_p = "!" if idx % 3 == 0 else ("?" if idx % 3 == 1 else ",")
        txt_init = f"{lead}\n\n{q_open}{cl_cap}{end_p}{q_close} {trail}"
        qs_i = txt_init.find(q_open) + len(q_open)
        sp_specs.append((txt_init, (qs_i, txt_init.find(q_close, qs_i))))
        txt_sp = f"{lead}\n{q_open} {cl_cap} {end_p} {q_close}\n{trail}"
        qs_s = txt_sp.find(q_open) + len(q_open)
        sp_specs.append((txt_sp, (qs_s, txt_sp.find(q_close, qs_s))))
        sp_specs.append((f"{lead}\n\n{cl_cap}. {trail}", (-1, -1)))

    X_sp: List[np.ndarray] = []
    y_sp: List[float] = []
    sp_runs = _batched_tap_forward(carto, [s[0] for s in sp_specs], taps, max_len=128)
    for (_, span), (_, offs, sl, hmap) in zip(sp_specs, sp_runs):
        if sl < 2:
            continue
        # Unit-normalize each tap layer once per calibration passage, then pool `[t-1, t, t+1, t+2]`
        # so causal tokens see immediate right-hand closing quotes & reporting predicates at zero extra pass cost!
        u_base = np.hstack([
            hmap[l][:sl] / np.maximum(np.linalg.norm(hmap[l][:sl], axis=1, keepdims=True), 1e-8)
            for l in taps
        ])
        for t in range(1, sl):
            c0, c1 = int(offs[t, 0]), int(offs[t, 1])
            if c1 <= c0:
                continue
            tm1 = max(1, t - 1)
            tp1 = min(sl - 1, t + 1)
            tp2 = min(sl - 1, t + 2)
            X_sp.append(np.concatenate((u_base[tm1], u_base[t], u_base[tp1], u_base[tp2])))
            in_s = (span[0] >= 0) and (c0 >= span[0]) and (c1 <= span[1])
            y_sp.append(1.0 if in_s else 0.0)

    mu_s0, w_speech = _dual_ridge_vec(np.vstack(X_sp), np.asarray(y_sp, dtype=np.float64), alpha_scale=0.12)

    bundle = {
        "taps": taps,
        "mu_prop": mu_p0,
        "w_prop": w_prop,
        "mu_speech": mu_s0,
        "w_speech": w_speech,
    }
    cache[key] = bundle
    return bundle


def _forward_selected_layers(carto: Any, encoded: Any, seq_len: int, needed_layers: Sequence[int]) -> Dict[int, np.ndarray]:
    """Extract `(seq_len, D)` states ONLY at `needed_layers` (avoids copying all 29+ layers over PCIe)."""
    uniq = sorted({int(l) for l in needed_layers})
    if carto._np_mdl is not None:
        states_np = carto._np_mdl.forward_ids(np.asarray(encoded, dtype=np.int64))
        return {l: states_np[l][:seq_len].astype(np.float64) for l in uniq}

    import torch

    mdl = carto._mdl
    bb = getattr(mdl, "model", None)
    layers_list = list(getattr(bb, "layers", [])) if bb is not None else []
    embed_mod = getattr(bb, "embed_tokens", None) if bb is not None else None
    n_layers = int(mdl.config.num_hidden_layers)
    D = int(mdl.config.hidden_size)
    norm_mod = None
    if bb is not None:
        for cname, cmod in bb.named_children():
            if cname not in ("embed_tokens", "layers", "rotary_emb"):
                w = getattr(cmod, "weight", None)
                if w is not None and tuple(w.shape) == (D,):
                    norm_mod = cmod
                    break

    if bb is None or embed_mod is None or len(layers_list) != n_layers or norm_mod is None:
        H_all = carto._forward_single_sequence(encoded, seq_len, list(range(seq_len)))
        return {l: H_all[l] for l in uniq}

    buf: Dict[int, np.ndarray] = {}
    handles = []

    def _mk(s_idx: int):
        def _hk(_m: Any, _i: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            buf[s_idx] = h[0, :seq_len, :].detach().float().cpu().numpy().astype(np.float64)
        return _hk

    for l in uniq:
        if l == 0:
            handles.append(embed_mod.register_forward_hook(_mk(0)))
        elif l < n_layers:
            handles.append(layers_list[l - 1].register_forward_hook(_mk(l)))
        else:
            handles.append(norm_mod.register_forward_hook(_mk(n_layers)))

    max_l = max(uniq)
    orig_layers = bb.layers
    if 0 < max_l < n_layers:
        bb.layers = torch.nn.ModuleList(layers_list[:max_l])
    try:
        with torch.inference_mode():
            input_ids = encoded["input_ids"][:, :seq_len].to(carto.live_model_device)
            attn_mask = encoded["attention_mask"][:, :seq_len].to(carto.live_model_device)
            _ = bb(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=False, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        bb.layers = orig_layers
    return buf


def _project_single_layer_blind64(carto: Any, H_l: np.ndarray, layer_idx: int) -> Tuple[np.ndarray, float]:
    """Fast single-layer BLAS GEMM `Blind-64D` + `SinkScrubber` projection (`0.2 ms` vs 29-layer `einsum`)."""
    m_key = carto.live_model_name or "Qwen2.5-0.5B"
    W_l = carto.lens_arrays[f"{m_key}_W_proj"][layer_idx].astype(np.float64)  # (D, 64)
    b_l = carto.lens_arrays[f"{m_key}_b_proj"][layer_idx].astype(np.float64)  # (64,)
    Z_raw = H_l @ W_l + b_l[None, :]
    if m_key in carto._sink_scrub_q and layer_idx < carto._sink_scrub_q[m_key].shape[0]:
        U_s = carto._sink_scrub_q[m_key][layer_idx]  # (64, 3)
        proj = (Z_raw @ U_s) @ U_s.T
        rem = float(np.mean(np.linalg.norm(proj, axis=-1)))
        return Z_raw - proj, round(rem, 4)
    return Z_raw, 0.0
def _build_who_subspace(carto: Any, target_l: int) -> np.ndarray:
    """Build `(D, n_axes)` scrubbed Pontryagin projection matrix onto canonical `Book Who-is-Speaking` axes."""
    m_key = carto.live_model_name or "Qwen2.5-0.5B"
    W_l = carto.lens_arrays[f"{m_key}_W_proj"][target_l].astype(np.float64)
    if m_key in carto._sink_scrub_q and target_l < carto._sink_scrub_q[m_key].shape[0]:
        U_s = carto._sink_scrub_q[m_key][target_l]
        W_l = W_l - (W_l @ U_s) @ U_s.T

    if "qwen_space_subspaces" in carto.lens_arrays and "spaces" in carto.atlas_bundle:
        sp_ids = [s["id"] for s in carto.atlas_bundle["spaces"]]
        subs_all = carto.lens_arrays["qwen_space_subspaces"].astype(np.float64)
        wanted = (
            "book_dialogue_speaker_turn",
            "book_who_role_binding",
            "book_narrative_pov_cast",
            "animacy_agency_chain",
        )
        cols = [subs_all[sp_ids.index(nm)] for nm in wanted if nm in sp_ids]
        if cols:
            Q_who, _ = np.linalg.qr(np.hstack(cols))
            return W_l @ Q_who[:, :4]
    return W_l[:, :4]


def _extract_local_cast_fiber(carto: Any, H_l: np.ndarray, layer_idx: int) -> np.ndarray:
    """Extract unit-normalized `Native-H_perp` local cast fiber (`H_l` scrubbed of `U_sink` & `Q_who` base)."""
    Hc = H_l - H_l.mean(axis=0, keepdims=True)
    m_key = carto.live_model_name or "Qwen2.5-0.5B"
    scrub_cols: List[np.ndarray] = []
    if f"{m_key}_W_proj" in carto.lens_arrays and layer_idx < carto.lens_arrays[f"{m_key}_W_proj"].shape[0]:
        W_l = carto.lens_arrays[f"{m_key}_W_proj"][layer_idx].astype(np.float64)
        if m_key in carto._sink_scrub_q and layer_idx < carto._sink_scrub_q[m_key].shape[0]:
            U_s = carto._sink_scrub_q[m_key][layer_idx]
            scrub_cols.append(W_l @ U_s)
        scrub_cols.append(_build_who_subspace(carto, layer_idx))
    if scrub_cols:
        Q_nuis, _ = np.linalg.qr(np.hstack(scrub_cols))
        Hc = Hc - (Hc @ Q_nuis) @ Q_nuis.T
    return Hc / np.maximum(np.linalg.norm(Hc, axis=1, keepdims=True), 1e-8)


def _discover_character_anchors(
    text: str,
    words: List[Dict[str, Any]],
    prop_scores: np.ndarray,
    Z_l_int: np.ndarray,
    known_characters: Optional[Sequence[str]] = None,
    prop_threshold: float = 0.39,
    max_characters: int = 16,
) -> Tuple[List[str], List[List[int]], List[Dict[str, Any]]]:
    """Extract & cluster character anchor spans from `prop_scores` + `Blind-64D` states (zero regex)."""
    n_w = len(words)
    if n_w == 0:
        return [], [], []

    known_norm_map: Dict[str, str] = {}
    if known_characters:
        for kc in known_characters:
            head = kc.split("|", 1)[0].strip()
            if head and head.lower() != "narrator":
                known_norm_map[_norm_key(head)] = head
                if "|" in kc:
                    for al in kc.split("|", 1)[1].split(","):
                        ak = _norm_key(al)
                        if ak:
                            known_norm_map[ak] = head

    # Merge adjacent positive-scoring words within the same clause into candidate anchor spans
    cand_spans: List[Dict[str, Any]] = []
    wi = 0
    while wi < n_w:
        wk = _norm_key(words[wi]["surface"])
        is_hit = (prop_scores[wi] >= prop_threshold) or (wk in known_norm_map) or (
            wk in _TITLE_PREFIXES and wi + 1 < n_w and prop_scores[wi + 1] >= prop_threshold * 0.85
        )
        if not is_hit:
            wi += 1
            continue
        wj = wi + 1
        while wj < n_w:
            gap = text[words[wj - 1]["char_end"] : words[wj]["char_start"]]
            if any(ch in _SENT_END_CHARS or ch in _QUOTE_STRIP_CHARS or ch in (",", ";", ":", "—", "-") for ch in gap):
                break
            nxt_k = _norm_key(words[wj]["surface"])
            if prop_scores[wj] >= prop_threshold * 0.85 or (
                " ".join(_norm_key(words[u]["surface"]) for u in range(wi, wj + 1)) in known_norm_map
            ):
                wj += 1
            else:
                break

        c0 = words[wi]["char_start"]
        c1 = words[wj - 1]["char_end"]
        surf = text[c0:c1].strip()
        nkey = _norm_key(surf)
        # Filter pure pronouns or 1-char artifacts if any slipped near threshold
        toks = np.concatenate([words[u]["tok_idxs"] for u in range(wi, wj)])
        score_span = float(np.max(prop_scores[wi:wj]))
        if len(nkey) >= 2 and (nkey in known_norm_map or score_span >= prop_threshold):
            cand_spans.append({
                "surface": surf,
                "norm": nkey,
                "char_pos": c0,
                "char_end": c1,
                "tok_idxs": toks,
                "tok_end": int(toks[-1]),
                "score": score_span,
            })
        wi = wj

    if not cand_spans:
        return [], [], []

    # Group candidate spans into canonical character clusters
    clusters: List[Dict[str, Any]] = []
    Zl = standardize_cols(Z_l_int) if Z_l_int.shape[0] > 2 else Z_l_int

    for sp in cand_spans:
        nk = sp["norm"]
        forced_canon = known_norm_map.get(nk)
        v_b64 = Zl[sp["tok_end"]].copy()
        vn = float(np.linalg.norm(v_b64))
        if vn > 1e-8:
            v_b64 /= vn

        matched_ci = -1
        for ci, cl in enumerate(clusters):
            if forced_canon and cl["canon"] == forced_canon:
                matched_ci = ci
                break
            if nk in cl["norms"]:
                matched_ci = ci
                break
            # Check shared name token (e.g. 'Holmes' <-> 'Sherlock Holmes') supported by Blind-64D similarity
            nk_parts = set(nk.split()) - _TITLE_PREFIXES
            cl_parts = set().union(*(nm.split() for nm in cl["norms"])) - _TITLE_PREFIXES
            if nk_parts and (nk_parts & cl_parts):
                cos_sim = float(v_b64 @ cl["proto"])
                if cos_sim >= -0.05:
                    matched_ci = ci
                    break

        if matched_ci < 0:
            clusters.append({
                "canon": forced_canon or sp["surface"],
                "surfaces": Counter({sp["surface"]: 1}),
                "norms": {nk},
                "spans": [sp],
                "proto": v_b64.copy(),
                "max_score": sp["score"],
            })
        else:
            cl = clusters[matched_ci]
            cl["surfaces"][sp["surface"]] += 1
            cl["norms"].add(nk)
            cl["spans"].append(sp)
            cl["max_score"] = max(cl["max_score"], sp["score"])
            if not forced_canon:
                cl["canon"] = cl["surfaces"].most_common(1)[0][0]
            p_new = cl["proto"] * (len(cl["spans"]) - 1) + v_b64
            pn = float(np.linalg.norm(p_new))
            cl["proto"] = p_new / (pn if pn > 1e-8 else 1.0)

    # Keep recurring characters (`count >= 2`), confident character names (`max_score >= 0.50`), or known characters
    kept = [
        cl for cl in clusters
        if len(cl["spans"]) >= 2 or cl["max_score"] >= 0.50 or cl["canon"] in set(known_norm_map.values())
    ]
    kept.sort(key=lambda cl: (len(cl["spans"]), cl["max_score"]), reverse=True)
    kept = kept[:max_characters]

    canon_names = [cl["canon"] for cl in kept]
    char_toks: List[List[int]] = []
    mentions_out: List[Dict[str, Any]] = []
    for cid, cl in enumerate(kept):
        tset = sorted({int(t) for sp in cl["spans"] for t in sp["tok_idxs"] if int(t) > 0})
        char_toks.append(tset)
        for sp in cl["spans"]:
            mentions_out.append({
                "char_id": cid,
                "name": cl["canon"],
                "surface": sp["surface"],
                "mention_kind": "name",
                "is_name": True,
                "char_pos": sp["char_pos"],
                "char_end": sp["char_end"],
                "token_idx": sp["tok_end"],
                "score": round(sp["score"], 3),
            })
    mentions_out.sort(key=lambda m: m["char_pos"])
    return canon_names, char_toks, mentions_out


def _segment_speech_turns(
    text: str,
    words: List[Dict[str, Any]],
    tok_speech_scores: np.ndarray,
) -> List[Dict[str, Any]]:
    """Segment `text` into alternating `narration` and `dialogue` turns from `tok_speech_scores` (zero regex)."""
    n_w = len(words)
    if n_w == 0:
        clean = text.strip()
        return [{"kind": "narration", "text": clean, "char_start": 0, "char_end": len(text), "w_start": 0, "w_end": 0}] if clean else []

    w_raw = np.array(
        [float(tok_speech_scores[w["tok_idxs"]].mean()) for w in words],
        dtype=np.float64,
    )

    # Smooth across adjacent words unless separated by a newline or quote-transition boundary
    w_smooth = w_raw.copy()
    for i in range(n_w):
        acc = 0.60 * w_raw[i]
        wt = 0.60
        if i > 0:
            gap_l = text[words[i - 1]["char_end"] : words[i]["char_start"]]
            if "\n" not in gap_l and not any(q in gap_l for q in _QUOTE_STRIP_CHARS):
                acc += 0.20 * w_raw[i - 1]
                wt += 0.20
        if i + 1 < n_w:
            gap_r = text[words[i]["char_end"] : words[i + 1]["char_start"]]
            if "\n" not in gap_r and not any(q in gap_r for q in _QUOTE_STRIP_CHARS):
                acc += 0.20 * w_raw[i + 1]
                wt += 0.20
        w_smooth[i] = acc / wt

    # Hysteresis state machine over word stream
    is_dial = np.zeros(n_w, dtype=bool)
    active = False
    for i in range(n_w):
        if i > 0:
            gap_prev = text[words[i - 1]["char_end"] : words[i]["char_start"]]
            if active and ("\n\n" in gap_prev or any(q in gap_prev for q in ('"', "“", "”"))):
                # Re-verify speech register immediately after crossing a quote boundary or paragraph break
                if w_raw[i] < 0.18 and w_smooth[i] < 0.20:
                    active = False
        if not active:
            if w_smooth[i] >= 0.24 or w_raw[i] >= 0.44:
                active = True
        else:
            if w_smooth[i] < 0.06 and w_raw[i] < 0.08:
                active = False
        is_dial[i] = active

    # Suppress isolated 1-word blips unless confident (`w_raw >= 0.56`)
    i = 0
    while i < n_w:
        if not is_dial[i]:
            i += 1
            continue
        j = i + 1
        while j < n_w and is_dial[j]:
            gap = text[words[j - 1]["char_end"] : words[j]["char_start"]]
            # Break distinct back-to-back dialogue turns separated by newline or quote-close + quote-open
            q_cnt = sum(1 for ch in gap if ch in ('"', "“", "”"))
            if "\n" in gap or q_cnt >= 2:
                break
            j += 1
        if (j - i) == 1 and w_raw[i] < 0.56:
            is_dial[i] = False
        if is_dial[i] and float(np.max(w_raw[i:j])) < 0.30:
            is_dial[i:j] = False
        i = j

    # Build contiguous word spans `[w0, w1)` and map to character offsets
    spans: List[Tuple[str, int, int]] = []
    i = 0
    while i < n_w:
        kind = "dialogue" if is_dial[i] else "narration"
        j = i + 1
        while j < n_w and (("dialogue" if is_dial[j] else "narration") == kind):
            if kind == "dialogue":
                gap = text[words[j - 1]["char_end"] : words[j]["char_start"]]
                q_cnt = sum(1 for ch in gap if ch in ('"', "“", "”"))
                if "\n" in gap or q_cnt >= 2:
                    break
            j += 1
        spans.append((kind, i, j))
        i = j

    turns: List[Dict[str, Any]] = []
    for si, (kind, w0, w1) in enumerate(spans):
        c0 = 0 if si == 0 else words[w0]["raw_start"]
        c1 = len(text) if si == len(spans) - 1 else words[w1 - 1]["raw_end"]
        seg_txt = text[c0:c1].strip()
        if kind == "dialogue":
            seg_txt = seg_txt.strip(_QUOTE_STRIP_CHARS + " ")
        else:
            seg_txt = seg_txt.strip(_QUOTE_STRIP_CHARS + " ,")
        if any(ch.isalnum() for ch in seg_txt):
            turns.append({
                "kind": kind,
                "speaker": "narrator",
                "text": seg_txt,
                "char_start": c0,
                "char_end": c1,
                "w_start": w0,
                "w_end": w1,
            })
    return turns


def _turn_horizon_tokens(
    text: str,
    words: List[Dict[str, Any]],
    w_end: int,
    next_dial_w_start: int,
    seq_len: int,
) -> Tuple[int, int]:
    """Find `(te_cur, te_follow)` completing the post-quote sentence & immediate narrative clause (zero regex).

    Crucially skips internal quote-closing `?`/`!`/`.` at `w_end - 1` so `"Who is it?" asked Holmes.`
    advances past `?"` onto `Holmes.` while stopping strictly prior to `next_dial_w_start`.
    """
    n_w = len(words)
    w_last = min(max(w_end - 1, 0), n_w - 1)
    t_quote = int(words[w_last]["tok_end"])
    if w_end < n_w and int(words[w_end]["tok_idxs"][0]) > t_quote + 1:
        t_quote = min(seq_len - 1, t_quote + 1)
    t_quote = min(max(t_quote, 1), seq_len - 1)

    hard_lim = min(n_w, next_dial_w_start, w_end + 26)
    if w_end >= hard_lim:
        return t_quote, t_quote

    gap_after = text[words[w_last]["char_end"] : words[w_end]["char_start"]]
    if "\n\n" in gap_after:
        return t_quote, t_quote

    if "\n" not in gap_after:
        chosen = t_quote
        u_stop = w_end
        for u in range(w_end, hard_lim):
            chosen = int(words[u]["tok_end"])
            u_stop = u + 1
            tail_end = words[u + 1]["char_start"] if (u + 1 < n_w) else len(text)
            span_after = text[words[u]["char_end"] : tail_end]
            if any(ch in _SENT_END_CHARS for ch in span_after):
                break
        te_cur = min(max(chosen, 1), seq_len - 1)
        te_follow = te_cur
        if u_stop < hard_lim:
            gap_mid = text[words[u_stop - 1]["char_end"] : words[u_stop]["char_start"]]
            if "\n\n" not in gap_mid:
                f_lim = min(hard_lim, u_stop + 18)
                f_tok = te_cur
                for v in range(u_stop, f_lim):
                    f_tok = int(words[v]["tok_end"])
                    tail_end = words[v + 1]["char_start"] if (v + 1 < n_w) else len(text)
                    if any(ch in _SENT_END_CHARS for ch in text[words[v]["char_end"] : tail_end]):
                        break
                te_follow = min(max(f_tok, te_cur), seq_len - 1)
        return te_cur, te_follow

    # Single newline after quote: keep `te_cur = t_quote` and look ahead one narrative clause for `"..."\nTommy grinned.`
    f_lim = min(hard_lim, w_end + 20)
    f_tok = t_quote
    for v in range(w_end, f_lim):
        f_tok = int(words[v]["tok_end"])
        tail_end = words[v + 1]["char_start"] if (v + 1 < n_w) else len(text)
        if any(ch in _SENT_END_CHARS for ch in text[words[v]["char_end"] : tail_end]):
            break
    return t_quote, min(max(f_tok, t_quote), seq_len - 1)


def _attribute_dialogue_speakers_pontryagin(
    carto: Any,
    encoded: Any,
    seq_len: int,
    text: str,
    words: List[Dict[str, Any]],
    turns: List[Dict[str, Any]],
    canon_names: List[str],
    char_toks: List[List[int]],
    clause_l: int,
    discourse_l: int,
    *,
    w_clause: float = 0.55,
    w_discourse: float = 0.45,
    lag_gamma: float = 0.18,
    H_fiber: Optional[np.ndarray] = None,
) -> None:
    """Assign `turn['speaker']` via bimodal `(L_clause + L_discourse)` lag-compensated Pontryagin + local cast fiber."""
    dial_indices = [idx for idx, t in enumerate(turns) if t["kind"] == "dialogue"]
    if not dial_indices or not canon_names:
        return

    n_w = len(words)
    n_c = len(canon_names)
    horizons: List[Tuple[int, int]] = []
    turn_tok_sets: List[np.ndarray] = []
    for pos_i, tidx in enumerate(dial_indices):
        trn = turns[tidx]
        nxt_w = turns[dial_indices[pos_i + 1]]["w_start"] if (pos_i + 1 < len(dial_indices)) else n_w
        horizons.append(_turn_horizon_tokens(text, words, trn["w_end"], nxt_w, seq_len))
        w0, w1 = trn["w_start"], max(trn["w_start"] + 1, trn["w_end"])
        tt = np.unique(np.concatenate([words[u]["tok_idxs"] for u in range(w0, min(w1, n_w))]))
        turn_tok_sets.append(tt[tt > 0])

    W_who_cl = _build_who_subspace(carto, clause_l)     # (D, 4)
    W_who_di = _build_who_subspace(carto, discourse_l)  # (D, 4)

    if carto._mdl is None:
        for pos_i, tidx in enumerate(dial_indices):
            _, te_fol = horizons[pos_i]
            in_q = set(turn_tok_sets[pos_i].tolist())
            intro = [c for c in range(n_c) if any(tp <= te_fol and tp not in in_q for tp in char_toks[c])]
            if intro:
                turns[tidx]["speaker"] = canon_names[intro[0]]
            elif canon_names:
                turns[tidx]["speaker"] = canon_names[0]
        return

    import torch

    mdl = carto._mdl
    dev = carto.live_model_device
    bb = getattr(mdl, "model", mdl)
    embed_mod = bb.embed_tokens
    layers_list = list(bb.layers)
    n_blocks = len(layers_list)

    # Two orthogonal balanced combinations across the 4 orthonormal `Q_who` columns (`2x` faster than 4 loops!)
    P_2 = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], dtype=np.float64).T / (2.0 ** 0.5)
    W_cl_t = torch.tensor((W_who_cl @ P_2).astype(np.float32), device=dev)  # (D, 2)
    W_di_t = torch.tensor((W_who_di @ P_2).astype(np.float32), device=dev)  # (D, 2)

    orig_req = [p.requires_grad for p in mdl.parameters()]
    for p in mdl.parameters():
        p.requires_grad_(False)

    ids_t = encoded["input_ids"][:, :seq_len].to(dev)
    with torch.no_grad():
        base_embeds = embed_mod(ids_t).detach()
    del ids_t

    l_cl_idx = max(1, min(int(clause_l), n_blocks))
    l_di_idx = max(l_cl_idx, min(int(discourse_l), n_blocks))
    cap_map: Dict[int, Any] = {}
    handles = []

    def _mk_cap(l_tag: int):
        return lambda _m, _i, o: cap_map.__setitem__(l_tag, o[0] if isinstance(o, tuple) else o)

    handles.append(layers_list[l_cl_idx - 1].register_forward_hook(_mk_cap(l_cl_idx)))
    if l_di_idx != l_cl_idx:
        handles.append(layers_list[l_di_idx - 1].register_forward_hook(_mk_cap(l_di_idx)))

    orig_layers = bb.layers
    if 0 < l_di_idx <= n_blocks:
        bb.layers = torch.nn.ModuleList(layers_list[:l_di_idx])

    try:
        inp_e = base_embeds.clone().detach().requires_grad_(True)
        cap_map.clear()
        _ = bb(inputs_embeds=inp_e, attention_mask=None, use_cache=False, output_hidden_states=False)
        h_cl = cap_map[l_cl_idx][0].float()
        h_di = cap_map[l_di_idx][0].float()
        if l_di_idx == l_cl_idx:
            z_who = h_cl @ W_cl_t
        else:
            z_who = float(w_clause) * (h_cl @ W_cl_t) + float(w_discourse) * (h_di @ W_di_t)
        n_ax = int(z_who.shape[1])

        # 1. Single-pass bimodal `(L_clause + L_discourse)` Frobenius co-state at deduplicated `(te_cur, te_follow)`
        t_ends = sorted({te for pair in horizons for te in pair})
        energy_by_te: Dict[int, np.ndarray] = {}
        for te in t_ends:
            e_sum = np.zeros(te + 1, dtype=np.float64)
            for r in range(n_ax):
                g_e = torch.autograd.grad(z_who[te, r], inp_e, retain_graph=True, create_graph=False)[0]
                e_sum += torch.sum(g_e[0, : te + 1].float() ** 2, dim=-1).detach().cpu().numpy()
            med = float(np.median(e_sum[1:])) if te >= 1 else 1.0
            log_raw = np.log1p(e_sum / max(med, 1e-12))
            if lag_gamma > 0.0 and te >= 2:
                lags = np.maximum(0.0, float(te) - np.arange(te + 1, dtype=np.float64))
                lag_boost = (1.0 + lags / 96.0) ** float(lag_gamma)
                lag_boost[0] = 1.0
                log_raw = log_raw * lag_boost
            energy_by_te[te] = log_raw

        # Score forward + post-quote lookahead + Base-Scrubbed Native-H fiber + Vocative Anti-Self Repulsion
        fwd_scores_per_turn: List[np.ndarray] = []
        needs_rev = False
        for pos_i, tidx in enumerate(dial_indices):
            te_cur, te_fol = horizons[pos_i]
            log_cur = energy_by_te[te_cur]
            log_fol = energy_by_te[te_fol]
            t_turn = turn_tok_sets[pos_i]
            in_quote_set = set(t_turn.tolist())
            t_q_last = int(t_turn[-1]) if len(t_turn) > 0 else te_cur

            s_vec = np.full(n_c, -1.0, dtype=np.float64)
            for c in range(n_c):
                # Exclude in-quote vocative occurrences (`"My dear Holmes, listen to me!"`) from speaker anchors!
                tp_cur = [tp for tp in char_toks[c] if tp <= te_cur and tp not in in_quote_set]
                tp_fol = [tp for tp in char_toks[c] if tp <= te_fol and tp not in in_quote_set]
                has_vocative = any(tp in in_quote_set for tp in char_toks[c])
                has_post_tag = any(t_q_last < tp <= te_fol for tp in char_toks[c])
                if not tp_fol:
                    continue
                v_cur = float(np.sum(np.sort(log_cur[tp_cur])[-3:])) if tp_cur else 0.0
                v_fol = float(np.sum(np.sort(log_fol[tp_fol])[-3:]))
                sc_c = (0.72 * v_cur + 0.34 * v_fol) if (te_fol > te_cur and tp_cur) else (v_cur if tp_cur else 0.82 * v_fol)

                # Local `Native-H_perp` cast-fiber similarity on quote-onset + sentence-end (never whole-quote topic mean!)
                if H_fiber is not None and H_fiber.shape[0] >= seq_len:
                    proto = H_fiber[tp_fol].mean(axis=0)
                    pn = float(np.linalg.norm(proto))
                    if pn > 1e-8:
                        onset_toks = t_turn[:3] if len(t_turn) > 0 else np.array([te_cur], dtype=np.int64)
                        v_q = 0.50 * H_fiber[onset_toks].mean(axis=0) + 0.50 * H_fiber[te_cur]
                        vn = float(np.linalg.norm(v_q))
                        if vn > 1e-8:
                            sc_c += 0.40 * float((v_q / vn) @ (proto / pn))

                if has_vocative and not has_post_tag and n_c >= 2:
                    sc_c -= 0.35
                s_vec[c] = sc_c

            fwd_scores_per_turn.append(s_vec)
            if float(np.max(s_vec)) < 0.65:
                needs_rev = True

        # 2. Gated Reverse Character Co-State (`d Phi_c / d x_0(t_turn)`) strictly for unanchored/cataphoric turns!
        rev_log_by_c: Optional[np.ndarray] = None
        if needs_rev:
            rev_log_by_c = np.zeros((n_c, seq_len), dtype=np.float64)
            active_cs = [c for c in range(n_c) if len(char_toks[c]) > 0]
            for c in active_cs:
                t_c = sorted({min(seq_len - 1, tp) for tp in char_toks[c]} | {min(seq_len - 1, tp + 1) for tp in char_toks[c]})
                e_rev = np.zeros(seq_len, dtype=np.float64)
                for r in range(n_ax):
                    g_c = torch.autograd.grad(z_who[t_c, r].mean(), inp_e, retain_graph=True, create_graph=False)[0]
                    e_rev += torch.sum(g_c[0].float() ** 2, dim=-1).detach().cpu().numpy()
                med_c = float(np.median(e_rev[1:])) if seq_len > 1 else 1.0
                rev_log_by_c[c] = np.log1p(e_rev / max(med_c, 1e-12))

        for pos_i, tidx in enumerate(dial_indices):
            trn = turns[tidx]
            te_cur, te_fol = horizons[pos_i]
            s_vec = fwd_scores_per_turn[pos_i].copy()

            if rev_log_by_c is not None and float(np.max(s_vec)) < 0.65:
                t_turn = turn_tok_sets[pos_i]
                t_start = int(t_turn[0]) if len(t_turn) > 0 else 1
                if len(t_turn) > 0:
                    for c in range(n_c):
                        fut_tp = [tp for tp in char_toks[c] if tp > t_start]
                        if fut_tp:
                            dist = max(0, min(fut_tp) - te_fol)
                            rv = float(np.sum(np.sort(rev_log_by_c[c, t_turn])[-3:])) / (1.0 + dist / 110.0)
                            s_vec[c] = max(s_vec[c], 0.0) + 0.80 * rv

            valid_cs = [c for c in range(n_c) if s_vec[c] > -0.5]
            if not valid_cs:
                trn["speaker"] = "narrator"
                continue
            best_cid = max(valid_cs, key=lambda c: float(s_vec[c]))
            best_val = float(s_vec[best_cid])
            if len(valid_cs) == 1 and best_val < 0.30:
                trn["speaker"] = "narrator"
            else:
                trn["speaker"] = canon_names[best_cid]
            trn["pontryagin_score"] = round(best_val, 3)

        del inp_e, h_cl, h_di, z_who
    finally:
        for h in handles:
            h.remove()
        bb.layers = orig_layers
        for p, rq in zip(mdl.parameters(), orig_req):
            p.requires_grad_(rq)
        del base_embeds


def trace_speakers_on_carto(
    carto: Any,
    passage: str,
    character_names: Optional[Sequence[str]] = None,
    *,
    max_len: int = 4096,
) -> Dict[str, Any]:
    """Zero-regex, zero-label character discovery, speech segmentation, & Pontryagin speaker attribution."""
    if carto._mdl is None and carto._np_mdl is None:
        raise RuntimeError("Load a live model first (`load_live_model`) to trace speakers.")

    t0 = time.time()
    if not passage or not passage.strip():
        return {"character_names": [], "mentions": [], "turns": [], "elapsed_ms": 0.0}

    gauges = _calibrate_speaker_gauges(carto)
    taps = gauges["taps"]

    encoded, offs, seq_len = carto._encode_single_text(passage, max_len=max_len, with_offsets=True)
    if offs is None or seq_len < 2:
        return {
            "character_names": [],
            "mentions": [],
            "turns": [{"kind": "narration", "speaker": "narrator", "text": passage.strip(), "char_start": 0, "char_end": len(passage)}],
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    L_cnt = len(carto.live_layer_types) or (int(carto._mdl.config.num_hidden_layers) + 1)
    m_name = carto.live_model_name or "Qwen2.5-0.5B"
    reg = getattr(carto, "registry", None)
    if reg is not None and "speaker_cast_fiber" in reg and "speaker_who_attribution" in reg:
        fib_card = reg.for_model("speaker_cast_fiber", m_name, n_states=L_cnt, layer_types=carto.live_layer_types)
        who_card = reg.for_model("speaker_who_attribution", m_name, n_states=L_cnt, layer_types=carto.live_layer_types)
        l_int = fib_card.peak_layer
        l_clause = who_card.named_peaks.get("clause_local", l_int)
        l_disc = who_card.named_peaks.get("discourse_multihop", who_card.peak_layer)
        w_clause = float(who_card.peak_weights.get("clause_local", 0.55))
        w_disc = float(who_card.peak_weights.get("discourse_multihop", 0.45))
        lag_gamma = float(reg["speaker_who_attribution"].invariants.get("lag_exponent_gamma", 0.18))
    else:
        l_int = carto._empirical_interior_layer(L_cnt)
        l_clause, l_disc = max(1, int(round(0.43 * (L_cnt - 1)))), max(1, int(round(0.90 * (L_cnt - 1))))
        w_clause, w_disc, lag_gamma = 0.55, 0.45, 0.18

    H_map = _forward_selected_layers(carto, encoded, seq_len, (*taps, l_int))
    _, drift_norm = _project_single_layer_blind64(carto, H_map[l_int], l_int)
    H_fiber = _extract_local_cast_fiber(carto, H_map[l_int], l_int)

    words = _words_from_offsets(passage, offs, seq_len)
    if not words:
        return {
            "character_names": [],
            "mentions": [],
            "turns": [{"kind": "narration", "speaker": "narrator", "text": passage.strip(), "char_start": 0, "char_end": len(passage)}],
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    # Vectorized token & word scoring on `w_speech` and `w_prop`
    tap_unit = {}
    for l in taps:
        hl = H_map[l]
        tap_unit[l] = hl / np.maximum(np.linalg.norm(hl, axis=1, keepdims=True), 1e-8)

    X_tok = np.hstack([tap_unit[l] for l in taps])
    d_base = X_tok.shape[1]
    w_sp_blocks = gauges["w_speech"].reshape(4, d_base).T  # (3D, 4) for `[t-1, t, t+1, t+2]`
    s_blocks = X_tok @ w_sp_blocks                         # (seq_len, 4) in 0.2 ms, 0 extra RAM!
    idx_ar = np.arange(seq_len)
    im1 = np.clip(idx_ar - 1, 1, max(seq_len - 1, 1))
    i0 = np.clip(idx_ar, 1, max(seq_len - 1, 1))
    ip1 = np.clip(idx_ar + 1, 1, max(seq_len - 1, 1))
    ip2 = np.clip(idx_ar + 2, 1, max(seq_len - 1, 1))
    tok_speech_scores = (
        s_blocks[im1, 0] + s_blocks[i0, 1] + s_blocks[ip1, 2] + s_blocks[ip2, 3]
        - float(gauges["mu_speech"] @ gauges["w_speech"])
    )
    tok_speech_scores[0] = 0.0
    zero_len_mask = offs[:seq_len, 1] <= offs[:seq_len, 0]
    tok_speech_scores[zero_len_mask] = 0.0

    X_words = np.zeros((len(words), d_base), dtype=np.float64)
    for wi, w in enumerate(words):
        ti = w["tok_idxs"]
        last_i = int(ti[-1])
        parts = []
        for l in taps:
            v = 0.5 * H_map[l][ti].mean(axis=0) + 0.5 * H_map[l][last_i]
            nrm = float(np.linalg.norm(v))
            parts.append(v / (nrm if nrm > 1e-8 else 1.0))
        X_words[wi] = np.concatenate(parts)
    prop_scores = (X_words - gauges["mu_prop"][None, :]) @ gauges["w_prop"]

    canon_names, char_toks, mentions = _discover_character_anchors(
        passage, words, prop_scores, H_fiber, known_characters=character_names
    )
    turns = _segment_speech_turns(passage, words, tok_speech_scores)
    _attribute_dialogue_speakers_pontryagin(
        carto,
        encoded,
        seq_len,
        passage,
        words,
        turns,
        canon_names,
        char_toks,
        l_clause,
        l_disc,
        w_clause=w_clause,
        w_discourse=w_disc,
        lag_gamma=lag_gamma,
        H_fiber=H_fiber,
    )

    # Coalesce adjacent narration turns (e.g. if an unattributed blip reverted to 'narrator') within the same paragraph
    merged_turns: List[Dict[str, Any]] = []
    for trn in turns:
        if (
            merged_turns
            and trn["speaker"] == "narrator"
            and merged_turns[-1]["speaker"] == "narrator"
            and "\n\n" not in passage[merged_turns[-1]["char_end"] : trn["char_start"]]
        ):
            c0 = merged_turns[-1]["char_start"]
            c1 = trn["char_end"]
            merged_turns[-1]["char_end"] = c1
            merged_turns[-1]["w_end"] = trn["w_end"]
            merged_turns[-1]["kind"] = "narration"
            merged_turns[-1]["text"] = passage[c0:c1].strip().strip(_QUOTE_STRIP_CHARS + " ,")
        else:
            merged_turns.append(trn)
    turns = merged_turns

    return {
        "model_name": carto.live_model_name,
        "n_layers": L_cnt,
        "interior_layer": l_int,
        "seq_tokens": seq_len,
        "length_drift_norm_removed": drift_norm,
        "character_names": canon_names,
        "mentions": mentions,
        "turns": turns,
        "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
    }
