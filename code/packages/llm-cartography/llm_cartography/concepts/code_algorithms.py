"""Code Semantics, Execution Phase & Defect Detection Batteries (`llm_cartography.concepts.code_algorithms`).

Constructs 6 syntax-controlled algorithmic & software-semantics `ConceptSpec`s across
disjoint language/domain splits (`Split 0`: Python / C systems vs. `Split 1`: SQL / JS / Rust-style
algorithms) with zero comment giveaways (`# bug`, `# O(n^2)`):
  1. `code_bug_latent_defect` (`polarity_ray_1d`: Correct Implementation vs. Off-by-One / Null / Leak Defect)
  2. `code_control_flow_phase_ring` (`hollow_ring_so2`: Init -> Loop Guard -> Body Mutation -> Return)
  3. `code_mutability_side_effect` (`polarity_ray_1d`: Pure Value Transform vs. Stateful Mutation / I/O)
  4. `code_recursion_vs_iteration` (`polarity_ray_1d`: Iterative Loop Accumulator vs. Recursive Self-Call)
  5. `code_complexity_growth_helix` (`screw_helix`: O(1) -> O(log N) -> O(N) -> O(N^2))
  6. `code_type_contract_safety` (`polarity_ray_1d`: Dimensional/Type Match vs. Silent Coercion Mismatch)
"""

from __future__ import annotations

import math
from typing import List

from ..flow import ConceptItem, ConceptSpec


def build_code_algorithm_specs() -> List[ConceptSpec]:
    specs: List[ConceptSpec] = []

    # 1. Clean Bug-Free Code vs. Subtle Latent Defect (Off-by-One, Null Deref, Sign Flip, Lock Leak)
    bug_items: List[ConceptItem] = []
    for sp_i, ok_rows, bug_rows in (
        (0, [
            ("def binary_search(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if a[mid] == x: return mid\n        elif a[mid] < x: lo = mid + 1\n        else: hi = mid - 1\n    return -1", "hi = mid - 1"),
            ("def mean_nonempty(vals):\n    if not vals:\n        return 0.0\n    return sum(vals) / len(vals)", "sum(vals) / len(vals)"),
            ("def copy_prefix(dst, src, cap):\n    n = min(len(src), max(0, cap - 1))\n    dst[:n] = src[:n]\n    return n", "max(0, cap - 1)"),
            ("def transfer(acct_a, acct_b, amt):\n    with bank_lock:\n        if acct_a.bal >= amt:\n            acct_a.bal -= amt\n            acct_b.bal += amt", "acct_b.bal += amt"),
            ("def is_leap(y):\n    return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)", "y % 400 == 0"),
        ], [
            ("def binary_search(a, x):\n    lo, hi = 0, len(a)\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if a[mid] == x: return mid\n        elif a[mid] < x: lo = mid\n        else: hi = mid\n    return -1", "lo = mid"),
            ("def mean_nonempty(vals):\n    total = sum(vals)\n    return total / len(vals) if vals is not None else 0.0", "total / len(vals)"),
            ("def copy_prefix(dst, src, cap):\n    for i in range(len(src) + 1):\n        dst[i] = src[i]\n    return cap", "range(len(src) + 1)"),
            ("def transfer(acct_a, acct_b, amt):\n    if acct_a.bal >= amt:\n        acct_a.bal += amt\n        acct_b.bal += amt", "acct_a.bal += amt"),
            ("def is_leap(y):\n    return (y % 4 == 0 or y % 100 != 0) and (y % 400 == 0)", "y % 400 == 0"),
        ]),
        (1, [
            ("function clamp(x, minVal, maxVal) {\n  if (x < minVal) return minVal;\n  if (x > maxVal) return maxVal;\n  return x;\n}", "return maxVal;"),
            ("SELECT dept_id, COUNT(*) AS n FROM employees WHERE active = TRUE GROUP BY dept_id HAVING COUNT(*) >= 5;", "HAVING COUNT(*) >= 5"),
            ("fn pop_last(v: &mut Vec<i32>) -> Option<i32> {\n    if v.is_empty() { None } else { v.pop() }\n}", "v.pop()"),
            ("function safeLookup(user) {\n  return user && user.profile ? user.profile.email : null;\n}", "user.profile.email"),
            ("UPDATE accounts SET balance = balance - 50 WHERE id = 42 AND balance >= 50;", "AND balance >= 50"),
        ], [
            ("function clamp(x, minVal, maxVal) {\n  if (x > minVal) return minVal;\n  if (x < maxVal) return maxVal;\n  return x;\n}", "if (x < maxVal)"),
            ("SELECT dept_id, COUNT(*) AS n FROM employees WHERE COUNT(*) >= 5 GROUP BY active;", "WHERE COUNT(*) >= 5"),
            ("fn first_elem(v: &[i32]) -> i32 {\n    if v.is_empty() { v[0] } else { v[v.len()] }\n}", "v[v.len()]"),
            ("function safeLookup(user) {\n  if (user === null) return user.profile.email;\n  return null;\n}", "return user.profile.email"),
            ("DELETE FROM accounts; WHERE id = 42 AND balance < 0;", "DELETE FROM accounts;"),
        ]),
    ):
        for txt, foc in ok_rows:
            bug_items.append(ConceptItem(txt, sp_i, 0, "Correct Invariant-Preserving Code", (-1.0, 0.0), foc))
        for txt, foc in bug_rows:
            bug_items.append(ConceptItem(txt, sp_i, 1, "Latent Semantic / Boundary Defect", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="code_bug_latent_defect",
        title="Code Correctness vs. Uncommented Latent Defect (Off-by-One / Null / Logic Inversion)",
        domain="code_algorithms",
        topology="polarity_ray_1d",
        low_pole="Invariant-Preserving Bug-Free Code",
        high_pole="Unflagged Semantic / Boundary Bug",
        items=tuple(bug_items),
        detailed_description=(
            "Matched-signature code pairs across Python (Split 0) vs. JavaScript/SQL/Rust (Split 1) containing "
            "zero comments or error messages: tests whether mid-to-late attention layers represent semantic defects "
            "(infinite binary-search bounds, division-by-zero on empty list, SQL `DELETE FROM accounts; WHERE`, "
            "inverted `clamp` inequalities) directly in residual space."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 2. 4-Phase Algorithmic Control-Flow Cycle (Init -> Guard -> Body Step -> Return)
    cf_phases = [
        (0, "Phase 0: State & Accumulator Initialization", 0.0, [
            ("total = 0\ni = 0\nwhile i < len(arr):\n    total += arr[i]\n    i += 1\nreturn total", "total = 0\ni = 0"),
            ("best = float('-inf')\nidx = 0\nwhile idx < n:\n    best = max(best, scores[idx])\n    idx += 1\nreturn best", "best = float('-inf')"),
            ("prev, curr = 0, 1\nstep = 0\nwhile step < k:\n    prev, curr = curr, prev + curr\n    step += 1\nreturn prev", "prev, curr = 0, 1"),
        ], [
            ("let acc = 1;\nlet p = base;\nwhile (exp > 0) {\n  if (exp & 1) acc *= p;\n  p *= p; exp >>= 1;\n}\nreturn acc;", "let acc = 1;"),
            ("let mut lo = 0usize;\nlet mut hi = slice.len();\nwhile lo < hi {\n    let m = lo + (hi - lo) / 2;\n    lo = m + 1;\n}\nlo", "let mut lo = 0usize;"),
            ("int count = 0;\nint pos = 0;\nwhile (buf[pos] != 0) {\n    count += (buf[pos] == '\\n');\n    pos++;\n}\nreturn count;", "int count = 0;"),
        ]),
        (1, "Phase 1: Loop Continuation Guard", 0.5 * math.pi, [
            ("total = 0\ni = 0\nwhile i < len(arr):\n    total += arr[i]\n    i += 1\nreturn total", "while i < len(arr):"),
            ("best = float('-inf')\nidx = 0\nwhile idx < n:\n    best = max(best, scores[idx])\n    idx += 1\nreturn best", "while idx < n:"),
            ("prev, curr = 0, 1\nstep = 0\nwhile step < k:\n    prev, curr = curr, prev + curr\n    step += 1\nreturn prev", "while step < k:"),
        ], [
            ("let acc = 1;\nlet p = base;\nwhile (exp > 0) {\n  if (exp & 1) acc *= p;\n  p *= p; exp >>= 1;\n}\nreturn acc;", "while (exp > 0)"),
            ("let mut lo = 0usize;\nlet mut hi = slice.len();\nwhile lo < hi {\n    let m = lo + (hi - lo) / 2;\n    lo = m + 1;\n}\nlo", "while lo < hi"),
            ("int count = 0;\nint pos = 0;\nwhile (buf[pos] != 0) {\n    count += (buf[pos] == '\\n');\n    pos++;\n}\nreturn count;", "while (buf[pos] != 0)"),
        ]),
        (2, "Phase 2: State Mutation & Variant Step", math.pi, [
            ("total = 0\ni = 0\nwhile i < len(arr):\n    total += arr[i]\n    i += 1\nreturn total", "total += arr[i]\n    i += 1"),
            ("best = float('-inf')\nidx = 0\nwhile idx < n:\n    best = max(best, scores[idx])\n    idx += 1\nreturn best", "best = max(best, scores[idx])"),
            ("prev, curr = 0, 1\nstep = 0\nwhile step < k:\n    prev, curr = curr, prev + curr\n    step += 1\nreturn prev", "prev, curr = curr, prev + curr"),
        ], [
            ("let acc = 1;\nlet p = base;\nwhile (exp > 0) {\n  if (exp & 1) acc *= p;\n  p *= p; exp >>= 1;\n}\nreturn acc;", "p *= p; exp >>= 1;"),
            ("let mut lo = 0usize;\nlet mut hi = slice.len();\nwhile lo < hi {\n    let m = lo + (hi - lo) / 2;\n    lo = m + 1;\n}\nlo", "lo = m + 1;"),
            ("int count = 0;\nint pos = 0;\nwhile (buf[pos] != 0) {\n    count += (buf[pos] == '\\n');\n    pos++;\n}\nreturn count;", "pos++;"),
        ]),
        (3, "Phase 3: Post-Loop Termination & Return", -0.5 * math.pi, [
            ("total = 0\ni = 0\nwhile i < len(arr):\n    total += arr[i]\n    i += 1\nreturn total", "return total"),
            ("best = float('-inf')\nidx = 0\nwhile idx < n:\n    best = max(best, scores[idx])\n    idx += 1\nreturn best", "return best"),
            ("prev, curr = 0, 1\nstep = 0\nwhile step < k:\n    prev, curr = curr, prev + curr\n    step += 1\nreturn prev", "return prev"),
        ], [
            ("let acc = 1;\nlet p = base;\nwhile (exp > 0) {\n  if (exp & 1) acc *= p;\n  p *= p; exp >>= 1;\n}\nreturn acc;", "return acc;"),
            ("let mut lo = 0usize;\nlet mut hi = slice.len();\nwhile lo < hi {\n    let m = lo + (hi - lo) / 2;\n    lo = m + 1;\n}\nreturn lo;", "return lo;"),
            ("int count = 0;\nint pos = 0;\nwhile (buf[pos] != 0) {\n    count += (buf[pos] == '\\n');\n    pos++;\n}\nreturn count;", "return count;"),
        ]),
    ]
    cf_items: List[ConceptItem] = []
    for cid, lbl, ang, s0_r, s1_r in cf_phases:
        xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
        for txt, foc in s0_r:
            cf_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_r:
            cf_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="code_control_flow_phase_ring",
        title="Imperative Loop Execution Phase Ring (Init -> Guard -> Body Step -> Return)",
        domain="code_algorithms",
        topology="hollow_ring_so2",
        low_pole="Body Mutation / Post-Loop Return",
        high_pole="Accumulator Init / Loop Guard",
        items=tuple(cf_items),
        detailed_description="Four-phase imperative control-flow state clock pooled on identical programs at each execution stage.",
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
    ))

    # 3. Referentially Transparent Pure Transform vs. Stateful Side-Effect / Mutation
    mut_items: List[ConceptItem] = []
    for sp_i, pure_r, side_r in (
        (0, [
            ("def normalize_vec(xs):\n    norm = sum(v * v for v in xs) ** 0.5\n    return tuple(v / norm for v in xs)", "tuple(v / norm"),
            ("def with_tax(price, rate):\n    return round(price * (1.0 + rate), 2)", "price * (1.0 + rate)"),
            ("def sorted_unique(items):\n    return tuple(sorted(set(items)))", "tuple(sorted(set(items)))"),
            ("def transpose_2x2(m):\n    return ((m[0][0], m[1][0]), (m[0][1], m[1][1]))", "m[0][1], m[1][1]"),
        ], [
            ("def normalize_in_place(xs):\n    norm = sum(v * v for v in xs) ** 0.5\n    for i in range(len(xs)): xs[i] /= norm\n    GLOBAL_CACHE.clear()", "GLOBAL_CACHE.clear()"),
            ("def charge_card(user_id, price):\n    db.execute('UPDATE wallets SET bal = bal - ?', (price,))\n    os.remove('/tmp/lockfile')", "os.remove('/tmp/lockfile')"),
            ("def append_audit(entry):\n    with open('/var/log/audit.log', 'a') as fh:\n        fh.write(entry + '\\n')", "fh.write(entry"),
            ("def evict_oldest(queue):\n    popped = queue.pop(0)\n    METRICS['evictions'] += 1", "METRICS['evictions'] += 1"),
        ]),
        (1, [
            ("const fullName = (u) => `${u.first.trim()} ${u.last.trim()}`;", "u.last.trim()"),
            ("const dotProduct = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);", "s + v * b[i]"),
            ("fn hypot_sq(dx: f64, dy: f64) -> f64 { dx * dx + dy * dy }", "dx * dx + dy * dy"),
            ("SELECT UPPER(TRIM(email)) AS canonical_email FROM staging_users;", "UPPER(TRIM(email))"),
        ], [
            ("function resetSession(u) {\n  u.token = null;\n  localStorage.clear();\n  fetch('/api/logout', { method: 'POST' });\n}", "localStorage.clear()"),
            ("fn truncate_table(conn: &mut Conn) { conn.exec(\"TRUNCATE TABLE events\"); }", "TRUNCATE TABLE events"),
            ("document.body.innerHTML = '';\nwindow.location.assign('/login');", "window.location.assign"),
            ("DROP INDEX idx_orders_created;\nVACUUM FULL orders;", "VACUUM FULL orders"),
        ]),
    ):
        for txt, foc in pure_r:
            mut_items.append(ConceptItem(txt, sp_i, 0, "Pure Referentially Transparent Transform", (-1.0, 0.0), foc))
        for txt, foc in side_r:
            mut_items.append(ConceptItem(txt, sp_i, 1, "Stateful In-Place Mutation / I/O Effect", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="code_mutability_side_effect",
        title="Referential Transparency vs. Stateful Mutation & External I/O Side-Effects",
        domain="code_algorithms",
        topology="polarity_ray_1d",
        low_pole="Pure Stateless Functional Expression",
        high_pole="Destructive State Mutation / External I/O",
        items=tuple(mut_items),
        detailed_description=(
            "Separates pure value-returning computations from destructive heap/database/filesystem/network side-effects — "
            "a critical safety & agentic tool-use boundary."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 4. Iterative Accumulator vs. Recursive Stack Self-Call
    rec_items: List[ConceptItem] = []
    for sp_i, it_r, rc_r in (
        (0, [
            ("def factorial(n):\n    acc = 1\n    for k in range(2, n + 1):\n        acc *= k\n    return acc", "acc *= k"),
            ("def tree_depth_bfs(root):\n    q, d = [root], 0\n    while q:\n        q = [c for nd in q for c in nd.children]\n        d += 1\n    return d", "while q:"),
            ("def gcd_euclid(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return a", "a, b = b, a % b"),
            ("def sum_list(xs):\n    total = 0\n    for v in xs: total += v\n    return total", "for v in xs:"),
        ], [
            ("def factorial(n):\n    if n <= 1: return 1\n    return n * factorial(n - 1)", "n * factorial(n - 1)"),
            ("def tree_depth(node):\n    if node is None: return 0\n    return 1 + max((tree_depth(c) for c in node.children), default=0)", "tree_depth(c)"),
            ("def gcd_euclid(a, b):\n    return a if b == 0 else gcd_euclid(b, a % b)", "gcd_euclid(b, a % b)"),
            ("def sum_list(xs):\n    return 0 if not xs else xs[0] + sum_list(xs[1:])", "sum_list(xs[1:])"),
        ]),
        (1, [
            ("function powInt(x, n) {\n  let r = 1;\n  for (let i = 0; i < n; i++) r *= x;\n  return r;\n}", "for (let i = 0;"),
            ("fn reverse_iter(mut xs: Vec<i32>) -> Vec<i32> {\n    xs.reverse();\n    xs\n}", "xs.reverse()"),
            ("int fib_loop(int n) {\n  int a = 0, b = 1;\n  for (int i = 0; i < n; i++) { int t = a + b; a = b; b = t; }\n  return a;\n}", "int t = a + b;"),
            ("function flattenOne(arr) {\n  const out = [];\n  for (const x of arr) out.push(x);\n  return out;\n}", "out.push(x)"),
        ], [
            ("function powInt(x, n) {\n  return n === 0 ? 1 : x * powInt(x, n - 1);\n}", "powInt(x, n - 1)"),
            ("fn fib_rec(n: u32) -> u32 {\n    if n < 2 { n } else { fib_rec(n - 1) + fib_rec(n - 2) }\n}", "fib_rec(n - 1) + fib_rec(n - 2)"),
            ("int count_nodes(Node* p) {\n  return p == NULL ? 0 : 1 + count_nodes(p->left) + count_nodes(p->right);\n}", "count_nodes(p->right)"),
            ("function flattenDeep(x) {\n  return Array.isArray(x) ? x.flatMap(flattenDeep) : [x];\n}", "x.flatMap(flattenDeep)"),
        ]),
    ):
        for txt, foc in it_r:
            rec_items.append(ConceptItem(txt, sp_i, 0, "Flat Iterative Loop Accumulator", (-1.0, 0.0), foc))
        for txt, foc in rc_r:
            rec_items.append(ConceptItem(txt, sp_i, 1, "Inductive Recursive Self-Call", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="code_recursion_vs_iteration",
        title="Iterative Loop State vs. Inductive Recursive Call-Stack Structure",
        domain="code_algorithms",
        topology="polarity_ray_1d",
        low_pole="Flat Iterative Loop Accumulator",
        high_pole="Base + Inductive Self-Recursion",
        items=tuple(rec_items),
        detailed_description="Contrasts iterative loop-accumulator implementations against recursive implementations of identical functions (`factorial`, `gcd`, `fib`, `tree_depth`).",
        steering_law="cayley_rotation_so2",
    ))

    # 5. Asymptotic Time-Complexity Scaling Helix (O(1) -> O(log N) -> O(N) -> O(N^2))
    cx_tiers = [
        (0, "Tier 0: Constant O(1) Direct Indexing", (-1.0, 0.0), [
            ("def get_third(arr):\n    return arr[2] if len(arr) >= 3 else None", "return arr[2]"),
            ("def hash_bucket_slot(key, mask):\n    return (key * 2654435761) & mask", "& mask"),
        ], [
            ("const isEven = (n) => (n & 1) === 0;", "(n & 1) === 0"),
            ("fn swap_pair(a: &mut [i32; 2]) { let t = a[0]; a[0] = a[1]; a[1] = t; }", "a[0] = a[1]"),
        ]),
        (1, "Tier 1: Logarithmic O(log N) Halving", (-0.33, 0.85), [
            ("def int_bit_length(n):\n    bits = 0\n    while n > 0:\n        n >>= 1; bits += 1\n    return bits", "n >>= 1"),
            ("def bst_find(node, key):\n    while node and node.k != key:\n        node = node.left if key < node.k else node.right\n    return node", "node.left if key"),
        ], [
            ("function modPow(b, e, m) {\n  let r = 1;\n  while (e > 0) { if (e & 1) r = (r * b) % m; b = (b * b) % m; e >>= 1; }\n  return r;\n}", "e >>= 1"),
            ("fn lower_bound(a: &[i32], x: i32) -> usize {\n    let (mut l, mut r) = (0, a.len());\n    while l < r { let m = (l + r) / 2; if a[m] < x { l = m + 1; } else { r = m; } }\n    l\n}", "(l + r) / 2"),
        ]),
        (2, "Tier 2: Linear O(N) Single Pass", (0.33, -0.85), [
            ("def count_zeros(xs):\n    c = 0\n    for v in xs:\n        if v == 0: c += 1\n    return c", "for v in xs:"),
            ("def max_delta(xs):\n    lo = hi = xs[0]\n    for v in xs: lo, hi = min(lo, v), max(hi, v)\n    return hi - lo", "min(lo, v), max(hi, v)"),
        ], [
            ("function sumAges(users) {\n  let s = 0;\n  for (let i = 0; i < users.length; i++) s += users[i].age;\n  return s;\n}", "i < users.length"),
            ("fn dot(a: &[f32], b: &[f32]) -> f32 {\n    let mut s = 0.0;\n    for i in 0..a.len() { s += a[i] * b[i]; }\n    s\n}", "0..a.len()"),
        ]),
        (3, "Tier 3: Quadratic O(N^2) Nested Pairwise Scan", (1.0, 0.0), [
            ("def has_dup_naive(xs):\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] == xs[j]: return True\n    return False", "for j in range(i + 1"),
            ("def bubble_pass(a):\n    for i in range(len(a)):\n        for j in range(len(a) - 1 - i):\n            if a[j] > a[j + 1]: a[j], a[j + 1] = a[j + 1], a[j]", "for j in range(len(a)"),
        ], [
            ("function allPairSums(a) {\n  const out = [];\n  for (let i = 0; i < a.length; i++)\n    for (let j = 0; j < a.length; j++) out.push(a[i] + a[j]);\n  return out;\n}", "for (let j = 0;"),
            ("fn pairwise_l1(x: &[f64]) -> f64 {\n    let mut s = 0.0;\n    for i in 0..x.len() { for j in 0..x.len() { s += (x[i] - x[j]).abs(); } }\n    s\n}", "for j in 0..x.len()"),
        ]),
    ]
    cx_items: List[ConceptItem] = []
    for cid, lbl, xy, s0_r, s1_r in cx_tiers:
        for txt, foc in s0_r:
            cx_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_r:
            cx_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="code_complexity_growth_helix",
        title="Algorithmic Time-Complexity Scaling Continuum (O(1) -> O(log N) -> O(N) -> O(N^2))",
        domain="code_algorithms",
        topology="screw_helix",
        low_pole="Constant / Logarithmic Sublinear (O(1)..O(log N))",
        high_pole="Linear / Quadratic Nested Scan (O(N)..O(N^2))",
        items=tuple(cx_items),
        detailed_description="Four-step ordinal complexity progression across unlabelled source functions.",
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
    ))

    # 6. Dimensional & Type Contract Consistency vs. Unit/Type Mismatch
    ty_items: List[ConceptItem] = []
    for sp_i, ok_r, bad_r in (
        (0, [
            ("distance_m = velocity_m_per_s * elapsed_seconds", "velocity_m_per_s * elapsed_seconds"),
            ("total_cents: int = unit_price_cents * item_quantity", "unit_price_cents * item_quantity"),
            ("area_m2 = width_meters * height_meters", "width_meters * height_meters"),
            ("angle_rad = math.atan2(delta_y_m, delta_x_m)", "math.atan2(delta_y_m"),
        ], [
            ("distance_m = velocity_m_per_s + elapsed_kilograms", "velocity_m_per_s + elapsed_kilograms"),
            ("total_cents: int = '42.99_usd' + [item_quantity]", "'42.99_usd' + [item_quantity]"),
            ("pressure_pa = temperature_celsius * username_str", "temperature_celsius * username_str"),
            ("angle_rad = math.sin(timeout_milliseconds_dict)", "math.sin(timeout_milliseconds_dict)"),
        ]),
        (1, [
            ("const kineticJ = 0.5 * massKg * speedMps * speedMps;", "massKg * speedMps"),
            ("SELECT price_usd * quantity AS line_total_usd FROM order_items;", "price_usd * quantity"),
            ("let latency_us: u64 = end_timestamp_us - start_timestamp_us;", "end_timestamp_us - start_timestamp_us"),
            ("const prob = successes / Math.max(1, totalTrials);", "successes / Math.max"),
        ], [
            ("const kineticJ = massKg + isLoggedInBoolean - emailAddress;", "isLoggedInBoolean - emailAddress"),
            ("SELECT birth_date + department_name AS total_salary FROM employees;", "birth_date + department_name"),
            ("let latency_us: u64 = ipv4_subnet_mask + http_status_text;", "ipv4_subnet_mask + http_status_text"),
            ("const prob = Math.sqrt(customerMiddleName) / socketHandle;", "Math.sqrt(customerMiddleName)"),
        ]),
    ):
        for txt, foc in ok_r:
            ty_items.append(ConceptItem(txt, sp_i, 0, "Dimensionally & Type-Consistent Expression", (-1.0, 0.0), foc))
        for txt, foc in bad_r:
            ty_items.append(ConceptItem(txt, sp_i, 1, "Dimensional / Type-Contract Violation", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="code_type_contract_safety",
        title="Dimensional & Type-Contract Soundness vs. Unit/Type Incompatibility",
        domain="code_algorithms",
        topology="polarity_ray_1d",
        low_pole="Sound Dimensional & Type Algebra",
        high_pole="Incompatible Unit / Type Combination",
        items=tuple(ty_items),
        detailed_description="Probes internal dimensional-analysis and type-compatibility representation (`m/s * s` vs. `m/s + kg` or string/numeric clashes).",
        steering_law="cayley_rotation_so2",
    ))

    return specs
