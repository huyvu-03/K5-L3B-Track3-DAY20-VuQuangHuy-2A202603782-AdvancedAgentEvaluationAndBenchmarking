"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin, verify_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    runs = sum(sprint["full_runs"] for sprint in sprint_plan["sprints"].values())
    runs += sprint_plan["regression_runs"]
    budget = full_run_cost_usd * runs * (1 + sprint_plan["safety_margin"])
    return math.ceil(Decimal(str(round(budget, 6))) * 100) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = verify_pin(BENCH_DIR)
    if not pin["ok"]:
        raise ValueError("Benchmark tree does not match its published pin")
    task_file = SLICES / "retail_dev_task_ids.json"
    if not verify_checksums(SLICES / "SHA256SUMS").get(task_file.name):
        raise ValueError(f"{task_file.name} does not match SHA256SUMS")
    task_data = json.loads(task_file.read_text(encoding="utf-8"))
    task_ids = task_data["task_ids"] if isinstance(task_data, dict) else task_data
    excluded_ids = {entry["id"] for entry in exclusions}

    lock_path = ROOT / "requirements.lock"
    lock = check_lockfile(lock_path)
    if not lock["ok"]:
        raise ValueError("Installed packages do not match requirements.lock: " + ", ".join(lock["mismatches"]))
    harness_git = harness_commit_sha()
    release = verify_harness_pin(HARNESS_DIR)
    if not release["ok"]:
        raise ValueError("Harness tree does not match the instructor release")
    prompt_path = ROOT / registry["harnesses"][harness]["system_prompt"]
    target = registry["targets"][model]
    user_sim = registry["simulators"][simulator]
    rel = baseline["reliability"]
    econ = baseline["economics"]
    sprint_plan = load_yaml(CONFIG / "sprint_plan.yaml")
    return {
        "team_name": team_name,
        "frozen_at": frozen_at if frozen_at is not None else datetime.now(ICT).isoformat(timespec="seconds"),
        "benchmark": {
            "name": "tau2-bench-retail",
            "repo_commit_sha": pin["commit_sha"],
            "task_ids_file": task_file.relative_to(ROOT).as_posix(),
            "task_ids_sha256": sha256_file(task_file),
            "total_tasks": len(task_ids),
            "evaluated_tasks": sum(task_id not in excluded_ids for task_id in task_ids),
            "audit_exclusions": exclusions,
        },
        "harness": {
            "git_commit_sha": harness_git["sha"],
            "sha_source": harness_git["source"],
            "dirty": harness_git["dirty"],
            "release_sha": release["release_sha"],
            "release_tree_match": release["ok"],
            "system_prompt_sha256": sha256_file(prompt_path),
        },
        "models": {
            "target_model": target["snapshot"],
            "target_model_params": target["params"],
            "user_simulator": user_sim["snapshot"],
            "user_simulator_params": user_sim["params"],
        },
        "protocol": {
            "k": k,
            "n_trials": n_trials,
            "guardrails": guard,
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"], sprint_plan),
        },
        "baseline_metrics": {
            "pass_1": round(rel["pass_1"], 4),
            "pass_k": round(rel["pass_k"], 4),
            "ci_95_pass_k": [round(value, 4) for value in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
            "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
            "p95_latency_sec": round(econ["p95_latency_sec"], 2),
            "eval_overhead_usd": round(econ["eval_overhead_usd"], 4),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(lock_path),
            "packages": lock["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    if not isinstance(m, dict):
        return ["Manifest must be a mapping"]
    problems = []
    sections = {}
    for name in ("benchmark", "harness", "models", "protocol", "baseline_metrics"):
        section = m.get(name)
        if not isinstance(section, dict):
            problems.append(f"{name} must be a mapping")
            section = {}
        sections[name] = section

    def nonempty(value):
        return isinstance(value, str) and bool(value.strip())

    def finite_number(value):
        return type(value) is int or (type(value) is float and math.isfinite(value))

    def probability(value):
        return finite_number(value) and 0 <= value <= 1

    name = m.get("team_name")
    if not nonempty(name) or "<" in name or ">" in name:
        problems.append("team_name must be a personal identifier")
    try:
        if datetime.fromisoformat(m.get("frozen_at")).utcoffset() is None:
            raise ValueError("missing timezone")
    except (TypeError, ValueError):
        problems.append("frozen_at must be an ISO-8601 timestamp with a timezone offset")

    for section, field, pattern in (
        ("benchmark", "repo_commit_sha", SHA1_RE), ("benchmark", "task_ids_sha256", SHA256_RE),
        ("harness", "git_commit_sha", SHA1_RE), ("harness", "system_prompt_sha256", SHA256_RE),
    ):
        value = sections[section].get(field)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            problems.append(f"{section}.{field} must be a lowercase hexadecimal digest")
    for field in ("target_model", "user_simulator"):
        value = sections["models"].get(field)
        if not nonempty(value) or any(marker in value.lower() for marker in ("latest", "preview")):
            problems.append(f"models.{field} must be a pinned snapshot")

    protocol = sections["protocol"]
    k, n = protocol.get("k"), protocol.get("n_trials")
    if type(k) is not int or type(n) is not int or not 1 <= k <= n:
        problems.append("protocol requires integer k and n_trials with 1 <= k <= n_trials")
    cap = protocol.get("hard_budget_cap_usd_n21_n23")
    if not finite_number(cap) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be positive")

    metrics = sections["baseline_metrics"]
    pass_k = metrics.get("pass_k")
    for field in ("pass_1", "pass_k"):
        if not probability(metrics.get(field)):
            problems.append(f"baseline_metrics.{field} must be between 0 and 1")
    ci = metrics.get("ci_95_pass_k")
    if (not isinstance(ci, list) or len(ci) != 2 or not all(map(probability, ci))
            or not probability(pass_k) or not ci[0] <= pass_k <= ci[1]):
        problems.append("baseline_metrics.ci_95_pass_k must contain pass_k")
    for field in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"):
        value = metrics.get(field)
        if not finite_number(value) or value < 0:
            problems.append(f"baseline_metrics.{field} must be finite and nonnegative")

    exclusions = sections["benchmark"].get("audit_exclusions")
    if not isinstance(exclusions, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for entry in exclusions:
            if (not isinstance(entry, dict) or not nonempty(entry.get("id"))
                    or entry.get("reason") not in ("Ambiguous-Instruction", "Checker-Bug")):
                problems.append("Each audit exclusion needs an id and a valid reason")
    if sections["harness"].get("dirty") is True:
        problems.append("harness.dirty must not be true")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
