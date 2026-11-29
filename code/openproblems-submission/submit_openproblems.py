"""One-command OpenProblems.bio v2 multi-repo PR preparation & submission tool.

Prepares (and optionally forks, pushes, and opens PRs for) the `observer_algebra`
method across all 6 `openproblems-bio/task_*` repositories:
  1. Runs pre-flight checks (`prepare_local_submission.py`, local/origin `main` sync,
     `gh` CLI auth check, and public HTTPS reachability of `robertdbak/multiview`).
  2. Clones each upstream `https://github.com/openproblems-bio/<task>.git` repo,
     creates branch `feat/add-observer-algebra`, copies `src/methods/observer_algebra/`
     (`config.vsh.yaml`, `script.py`, `project.toml`, `project.strict.toml`), and
     idempotently registers `observer_algebra` in:
       - `src/workflows/run_benchmark/config.vsh.yaml` (`dependencies:`)
       - `src/workflows/run_benchmark/main.nf` (`methods = [...]`)
       - `CHANGELOG.md` (`NEW FUNCTIONALITY`)
  3. With `--dry-run` (default), stages all 6 commits locally and prints diffs with
     zero remote writes. With `--push` (and optional `--open-pr`), forks each upstream
     repo under the authenticated GitHub user, pushes the branch, and opens the PR.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
UPSTREAM_ORG = "openproblems-bio"
METHOD_NAME = "observer_algebra"
MULTIVIEW_HTTPS_URL = "https://github.com/robertdbak/multiview"
DEFAULT_ROBERTDBAK_SSH_KEY = Path("/home/robert/.ssh/id_ed25519_robertdbak_multiview")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    headline: str
    upstream_note: str = ""


TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        "task_spatially_variable_genes",
        "Closed-form Algebraic H4 spatial characteristic-function variance test on raw `layers['counts']` and isotropic `obsm['spatial']`.",
    ),
    TaskSpec(
        "task_predict_modality",
        "Closed-form two-level Laird-Ware `HarmonicSupervisedMultiObserver` cross-modality predictor on raw `layers['counts']`.",
    ),
    TaskSpec(
        "task_label_projection",
        "Closed-form Stein-H4 `HarmonicClassificationMultiObserver` cell-type label projection across all raw `layers['counts']` genes.",
    ),
    TaskSpec(
        "task_batch_integration",
        "Unsupervised two-level Laird-Ware `MultiObserverCalculus` batch integration (`method_types: [embedding]`, Fisher + PoE Bures-aligned `obsm['X_emb']`).",
    ),
    TaskSpec(
        "task_perturbation_prediction",
        "Closed-form `HarmonicSupervisedMultiObserver` + Wachter `audit_observers` perturbation predictor (with optional `--disable_pseudolabel` / `--profile strict`).",
    ),
    TaskSpec(
        "task_foundation_models",
        "Closed-form Multi-Observer Algebra consensus + Stein-H4 classification across foundation-model views and raw `layers['counts']`.",
        upstream_note="Upstream repo currently has `src/api/` only (no `src/workflows/run_benchmark/` yet).",
    ),
)

TASK_BY_NAME = {t.name: t for t in TASKS}


def _find_gh() -> str:
    for cand in (shutil.which("gh"), "/snap/bin/gh", "/usr/bin/gh", "/home/linuxbrew/.linuxbrew/bin/gh"):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("GitHub CLI (`gh`) not found in PATH or /snap/bin/gh.")


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _check_multiview_public() -> bool:
    """Unauthenticated HTTP HEAD check (mirroring OpenProblems CI `check_config.py`)."""
    req = urllib.request.Request(MULTIVIEW_HTTPS_URL, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= int(resp.status) < 400
    except (urllib.error.URLError, TimeoutError):
        return False


def _get_gh_login(gh_bin: str) -> str:
    proc = _run([gh_bin, "api", "user", "--jq", ".login"], check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _check_multiview_main_synced() -> tuple[str, str, bool]:
    head = _run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).stdout.strip()
    orig = _run(["git", "rev-parse", "origin/main"], cwd=REPO_ROOT, check=False).stdout.strip()
    dirty = bool(_run(["git", "status", "--porcelain"], cwd=REPO_ROOT).stdout.strip())
    return head, orig, (head == orig and not dirty)


def patch_run_benchmark_config(cfg_path: Path, method_name: str = METHOD_NAME) -> bool:
    """Insert `- name: methods/<method_name>` at the end of the `methods/*` block in `run_benchmark/config.vsh.yaml`."""
    if not cfg_path.is_file():
        return False
    text = cfg_path.read_text(encoding="utf-8")
    target_entry = f"methods/{method_name}"
    if re.search(rf"^\s*-\s*name:\s*['\"]?{re.escape(target_entry)}['\"]?\s*$", text, flags=re.MULTILINE):
        return False

    lines = text.splitlines(keepends=True)
    last_method_idx = -1
    indent = "  "
    for idx, line in enumerate(lines):
        m = re.match(r"^(\s*)-\s*name:\s*['\"]?methods/[A-Za-z0-9_/-]+['\"]?\s*$", line)
        if m:
            last_method_idx = idx
            indent = m.group(1)

    if last_method_idx < 0:
        raise RuntimeError(f"Could not locate `- name: methods/...` block in {cfg_path}")

    nl = "\r\n" if lines[last_method_idx].endswith("\r\n") else "\n"
    lines.insert(last_method_idx + 1, f"{indent}- name: {target_entry}{nl}")
    cfg_path.write_text("".join(lines), encoding="utf-8")
    return True


def patch_run_benchmark_main_nf(nf_path: Path, method_name: str = METHOD_NAME) -> bool:
    """Append `<method_name>` to `methods = [ ... ]` in `run_benchmark/main.nf`."""
    if not nf_path.is_file():
        return False
    text = nf_path.read_text(encoding="utf-8")

    m = re.search(r"(^[ \t]*methods\s*=\s*\[\s*\n)(.*?)(^[ \t]*\])", text, flags=re.MULTILINE | re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not locate `methods = [ ... ]` list in {nf_path}")

    header, body, footer = m.group(1), m.group(2), m.group(3)
    if re.search(rf"\b{re.escape(method_name)}\b", body):
        return False

    body_lines = body.splitlines(keepends=True)
    last_code_idx = -1
    item_indent = "  "
    for idx in range(len(body_lines) - 1, -1, -1):
        stripped = body_lines[idx].strip()
        if stripped and not stripped.startswith("//"):
            last_code_idx = idx
            lead_m = re.match(r"^([ \t]*)", body_lines[idx])
            if lead_m:
                item_indent = lead_m.group(1)
            break

    if last_code_idx < 0:
        raise RuntimeError(f"`methods = [...]` block in {nf_path} appears empty")

    prev_line = body_lines[last_code_idx]
    nl = "\r\n" if prev_line.endswith("\r\n") else "\n"
    prev_core = prev_line.rstrip("\r\n")
    if not prev_core.rstrip().endswith(","):
        body_lines[last_code_idx] = prev_core.rstrip() + "," + nl
    body_lines.insert(last_code_idx + 1, f"{item_indent}{method_name}{nl}")

    patched = text[: m.start()] + header + "".join(body_lines) + footer + text[m.end() :]
    nf_path.write_text(patched, encoding="utf-8")
    return True


def patch_changelog(changelog_path: Path, spec: TaskSpec, method_name: str = METHOD_NAME) -> bool:
    """Add a concise entry under the top release's `NEW FUNCTIONALITY` section in `CHANGELOG.md`."""
    if not changelog_path.is_file():
        return False
    text = changelog_path.read_text(encoding="utf-8")
    if f"methods/{method_name}" in text or f"`{method_name}`" in text:
        return False

    bullet = f"* Add `methods/{method_name}` (Observer Algebra / `multiobserver`): {spec.headline}\n"
    m_sec = re.search(r"^(##\s+new functionality\s*\n)", text, flags=re.IGNORECASE | re.MULTILINE)
    first_h1 = [m.start() for m in re.finditer(r"^#\s+\S+", text, flags=re.MULTILINE)]
    second_h1_pos = first_h1[1] if len(first_h1) >= 2 else len(text)

    if m_sec and m_sec.start() < second_h1_pos:
        insert_at = m_sec.end()
        rest = text[insert_at:].lstrip("\n")
        patched = text[:insert_at] + "\n" + bullet + "\n" + rest
    elif first_h1:
        h1_end = text.find("\n", first_h1[0])
        insert_at = len(text) if h1_end < 0 else h1_end + 1
        patched = text[:insert_at] + "\n## NEW FUNCTIONALITY\n\n" + bullet + text[insert_at:]
    else:
        patched = f"# {spec.name} devel\n\n## NEW FUNCTIONALITY\n\n{bullet}\n" + text

    changelog_path.write_text(patched, encoding="utf-8")
    return True


def build_pr_body(spec: TaskSpec) -> str:
    note_block = f"\n> **Note:** {spec.upstream_note}\n" if spec.upstream_note else ""
    return (
        f"## Summary\n\n"
        f"Adds **`methods/{METHOD_NAME}`** (**Observer Algebra** via [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver)) to `{spec.name}`.\n\n"
        f"- **Method:** {spec.headline}\n"
        f"- **Raw-data & zero-heuristics contract:** Reads unmodified raw inputs (`preferred_normalization` declared in `config.vsh.yaml`) with declarative sensor units (`project.toml` / `--profile strict` `project.strict.toml`), zero neural-network SGD, and closed-form linear algebra on CPU (`openproblems/base_python:1`) or CUDA (`--device auto`).\n"
        f"- **Packaging:** Pull-based install from Git (`multiobserver @ git+https://github.com/robertdbak/multiview.git@main#subdirectory=code/packages/multiobserver`, `upgrade: false`) with fast `info.test_default` settings for `viash test`.\n"
        f"{note_block}\n"
        f"## Checklist\n\n"
        f"- [x] Added `src/methods/{METHOD_NAME}/` (`config.vsh.yaml`, `script.py`, `project.toml`, `project.strict.toml`)\n"
        f"- [x] Registered `methods/{METHOD_NAME}` in `src/workflows/run_benchmark/` (where present) and `CHANGELOG.md`\n"
        f"- [x] Verified component metadata & output `.h5ad` slot contracts\n"
    )


def stage_one_task(
    spec: TaskSpec,
    work_dir: Path,
    *,
    branch: str,
    push: bool,
    open_pr: bool,
    gh_bin: str,
    gh_user: str,
    ssh_key: str,
) -> dict[str, str]:
    src_comp = HERE / spec.name / "src" / "methods" / METHOD_NAME
    if not src_comp.is_dir():
        raise FileNotFoundError(f"Missing local component directory: {src_comp}")

    repo_dir = work_dir / spec.name
    if repo_dir.exists():
        shutil.rmtree(repo_dir)

    upstream_https = f"https://github.com/{UPSTREAM_ORG}/{spec.name}.git"
    print(f"\n[{spec.name}] Cloning {upstream_https} ...", flush=True)
    _run(["git", "clone", "--depth", "1", upstream_https, str(repo_dir)])
    _run(["git", "checkout", "-B", branch], cwd=repo_dir)

    # Match author identity from parent multiview repo
    git_name = _run(["git", "config", "user.name"], cwd=REPO_ROOT, check=False).stdout.strip() or "Robert Bak"
    git_email = _run(["git", "config", "user.email"], cwd=REPO_ROOT, check=False).stdout.strip() or "robert_d_bak@pm.me"
    _run(["git", "config", "user.name", git_name], cwd=repo_dir)
    _run(["git", "config", "user.email", git_email], cwd=repo_dir)
    if ssh_key:
        _run(["git", "config", "core.sshCommand", f"ssh -i {ssh_key} -o IdentitiesOnly=yes"], cwd=repo_dir)

    dest_comp = repo_dir / "src" / "methods" / METHOD_NAME
    if dest_comp.exists():
        shutil.rmtree(dest_comp)
    dest_comp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_comp, dest_comp)
    assert not (dest_comp / "multiobserver").exists(), f"{dest_comp}: unexpected vendored multiobserver/"

    wf_cfg_patched = patch_run_benchmark_config(repo_dir / "src" / "workflows" / "run_benchmark" / "config.vsh.yaml")
    wf_nf_patched = patch_run_benchmark_main_nf(repo_dir / "src" / "workflows" / "run_benchmark" / "main.nf")
    cl_patched = patch_changelog(repo_dir / "CHANGELOG.md", spec)

    pr_title = f"Add Observer Algebra (`methods/{METHOD_NAME}`) method"
    pr_body = build_pr_body(spec)
    pr_body_file = work_dir / f"{spec.name}_PR_BODY.md"
    pr_body_file.write_text(pr_body, encoding="utf-8")

    _run(["git", "add", "-A"], cwd=repo_dir)
    diff_stat = _run(["git", "diff", "--cached", "--stat"], cwd=repo_dir).stdout.strip()
    _run(["git", "commit", "-m", pr_title], cwd=repo_dir)
    commit_sha = _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir).stdout.strip()

    print(
        f"[{spec.name}] Committed {commit_sha} on `{branch}` "
        f"(run_benchmark.vsh={wf_cfg_patched}, main.nf={wf_nf_patched}, CHANGELOG={cl_patched}):\n{diff_stat}",
        flush=True,
    )

    pr_url = ""
    if push:
        if not gh_user:
            raise RuntimeError("Cannot `--push` without an authenticated `gh` CLI session.")
        print(f"[{spec.name}] Ensuring fork `{gh_user}/{spec.name}` exists ...", flush=True)
        _run([gh_bin, "repo", "fork", f"{UPSTREAM_ORG}/{spec.name}", "--clone=false"], cwd=repo_dir)
        fork_url = (
            f"git@github.com:{gh_user}/{spec.name}.git"
            if ssh_key
            else f"https://github.com/{gh_user}/{spec.name}.git"
        )
        _run(["git", "remote", "add", "fork", fork_url], cwd=repo_dir, check=False)
        _run(["git", "remote", "set-url", "fork", fork_url], cwd=repo_dir)
        if not ssh_key:
            _run([gh_bin, "auth", "setup-git"], cwd=repo_dir, check=False)
        print(f"[{spec.name}] Pushing `{branch}` -> `{fork_url}` ...", flush=True)
        _run(["git", "push", "-u", "--force-with-lease", "fork", branch], cwd=repo_dir)

        if open_pr:
            existing = _run(
                [
                    gh_bin,
                    "pr",
                    "list",
                    "--repo",
                    f"{UPSTREAM_ORG}/{spec.name}",
                    "--head",
                    f"{gh_user}:{branch}",
                    "--json",
                    "url",
                    "--jq",
                    ".[0].url",
                ],
                cwd=repo_dir,
                check=False,
            ).stdout.strip()
            if existing:
                pr_url = existing
                print(f"[{spec.name}] Existing PR already open: {pr_url}", flush=True)
            else:
                created = _run(
                    [
                        gh_bin,
                        "pr",
                        "create",
                        "--repo",
                        f"{UPSTREAM_ORG}/{spec.name}",
                        "--base",
                        "main",
                        "--head",
                        f"{gh_user}:{branch}",
                        "--title",
                        pr_title,
                        "--body-file",
                        str(pr_body_file),
                    ],
                    cwd=repo_dir,
                )
                pr_url = created.stdout.strip().splitlines()[-1]
                print(f"[{spec.name}] Opened PR: {pr_url}", flush=True)

    return {
        "task": spec.name,
        "commit": commit_sha,
        "repo_dir": str(repo_dir),
        "pr_url": pr_url,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare and submit Observer Algebra PRs to OpenProblems.bio v2")
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        help="Task names to stage/submit, or 'all' (default: all 6 tasks).",
    )
    p.add_argument(
        "--work-dir",
        default="",
        help="Staging directory for cloned task repos (defaults to a temporary directory in --dry-run or /tmp/openproblems-observer-prs).",
    )
    p.add_argument("--branch", default="feat/add-observer-algebra", help="Git branch name for PRs.")
    p.add_argument("--dry-run", action="store_true", help="Clone, patch, and commit locally without forking or pushing.")
    p.add_argument("--push", action="store_true", help="Fork upstream task repos and push the feature branch.")
    p.add_argument("--open-pr", action="store_true", help="Open GitHub PRs against openproblems-bio/task_* (implies --push).")
    p.add_argument("--ssh-key", default="", help="Optional SSH private key path when pushing via git@github.com.")
    p.add_argument("--skip-local-tests", action="store_true", help="Skip re-running prepare_local_submission.py.")
    p.add_argument(
        "--allow-private-multiview",
        action="store_true",
        help="Override the public-repo safety check on robertdbak/multiview (not recommended for live PRs).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    do_open_pr = bool(args.open_pr)
    do_push = bool(args.push or do_open_pr)
    if args.dry_run and do_push:
        raise SystemExit("Pass either `--dry-run` or `--push` / `--open-pr`, not both.")

    if "all" in args.tasks:
        selected = list(TASKS)
    else:
        unknown = [t for t in args.tasks if t not in TASK_BY_NAME]
        if unknown:
            raise SystemExit(f"Unknown task(s): {unknown}. Valid choices: {list(TASK_BY_NAME)}")
        selected = [TASK_BY_NAME[t] for t in args.tasks]

    print("== OpenProblems.bio Pre-flight Checks ==", flush=True)
    if not args.skip_local_tests:
        _run([sys.executable, str(HERE / "prepare_local_submission.py")], cwd=HERE)
        print("  [OK] Local Viash config + synthetic `.h5ad` contract tests passed.", flush=True)

    head_sha, orig_sha, synced = _check_multiview_main_synced()
    print(
        f"  [{'OK' if synced else 'WARN'}] multiview HEAD={head_sha[:10]} origin/main={orig_sha[:10] if orig_sha else 'unset'} "
        f"({'clean & synced' if synced else 'uncommitted changes or ahead of origin/main'})",
        flush=True,
    )

    gh_bin = _find_gh()
    gh_user = _get_gh_login(gh_bin)
    ssh_key = args.ssh_key
    if not ssh_key and gh_user == "robertdbak" and DEFAULT_ROBERTDBAK_SSH_KEY.is_file():
        ssh_key = str(DEFAULT_ROBERTDBAK_SSH_KEY)
    print(f"  [{'OK' if gh_user else 'WARN'}] `gh` CLI active account: {gh_user or 'not logged in'}", flush=True)

    is_public = _check_multiview_public()
    print(
        f"  [{'OK' if is_public else 'BLOCKER'}] Public HTTPS access to {MULTIVIEW_HTTPS_URL}: "
        f"{'PUBLIC (reachable by OpenProblems CI)' if is_public else 'PRIVATE (OpenProblems CI pip install & check_config URL check will fail until made Public)'}",
        flush=True,
    )

    if do_push and not synced:
        raise SystemExit(
            "Refusing to `--push` while local `multiview` repo has uncommitted or unpushed changes on `main`.\n"
            "Commit and push `multiview` to `origin/main` first so `@main` in `config.vsh.yaml` matches."
        )
    if do_push and not is_public and not args.allow_private_multiview:
        raise SystemExit(
            "Refusing to `--push` while `https://github.com/robertdbak/multiview` is still Private.\n"
            "Make `robertdbak/multiview` Public first (Settings -> Change visibility -> Public), then re-run!"
        )

    if args.work_dir:
        wdir = Path(args.work_dir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
        results = [
            stage_one_task(
                spec,
                wdir,
                branch=args.branch,
                push=do_push,
                open_pr=do_open_pr,
                gh_bin=gh_bin,
                gh_user=gh_user,
                ssh_key=ssh_key,
            )
            for spec in selected
        ]
    else:
        with tempfile.TemporaryDirectory(prefix="openproblems_prs_") as td:
            wdir = Path(td)
            results = [
                stage_one_task(
                    spec,
                    wdir,
                    branch=args.branch,
                    push=do_push,
                    open_pr=do_open_pr,
                    gh_bin=gh_bin,
                    gh_user=gh_user,
                    ssh_key=ssh_key,
                )
                for spec in selected
            ]

    mode_lbl = "PUSH + OPEN PR" if do_open_pr else ("PUSH BRANCHES" if do_push else "DRY-RUN VERIFIED")
    print(f"\n== Summary ({mode_lbl}: {len(results)}/{len(selected)} tasks) ==", flush=True)
    for r in results:
        extra = f" -> {r['pr_url']}" if r["pr_url"] else ""
        print(f"  - {r['task']}: commit {r['commit']}{extra}", flush=True)


if __name__ == "__main__":
    main()
