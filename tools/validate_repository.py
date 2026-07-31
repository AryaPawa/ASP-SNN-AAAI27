from __future__ import annotations

import ast
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PATHS = (
    "README.md",
    "artifacts/README.md",
    "artifacts/datasets/manifest.yaml",
    "artifacts/source_diagnostics/README.md",
    "artifacts/source_diagnostics/configs/modelnet10.yaml",
    "artifacts/source_diagnostics/configs/modelnet40.yaml",
    "docs/REPOSITORY_SCOPE.md",
    "docs/PAPER_CODE_CROSSCHECK.md",
    "experiments/modelnet/README.md",
    "experiments/shapenetpart/README.md",
    "experiments/s3dis/README.md",
    "experiments/foveated_imagenet100/README.md",
    "tools/validate_diagnostic_weights.py",
)
IGNORED_DIR_NAMES = {
    ".git", ".pytest_cache", ".mypy_cache", "__pycache__", "AAAI",
    "." + "clau" + "de", ".idea", ".vscode", ".venv", "venv",
}
FORBIDDEN_PATH_TOKENS = {
    "scan" + "object",
    "ci" + "far",
    "n" + "mnist",
    "n-" + "mnist",
}
FORBIDDEN_TEXT_TOKENS = FORBIDDEN_PATH_TOKENS | {
    "clau" + "de",
    "anthro" + "pic",
}
PUBLIC_TEXT_SUFFIXES = {
    ".csv", ".json", ".md", ".py", ".sh", ".txt", ".yaml", ".yml",
}
FORBIDDEN_SUFFIXES = {
    ".pdf", ".pt", ".pth", ".ckpt", ".pyc", ".pyo", ".h5", ".hdf5",
    ".npy", ".npz", ".zip", ".tar", ".gz",
}
DIAGNOSTIC_WEIGHT_ROOT = Path("artifacts/source_diagnostics/weights")
DIAGNOSTIC_RESULT_ROOT = Path("artifacts/source_diagnostics/results")
EXPECTED_DIAGNOSTIC_COUNTS = {
    "modelnet10": {"weights": 25, "json": 50, "csv": 5},
    "modelnet40": {"weights": 25, "json": 50, "csv": 5},
}
# T20 (AAAI checklist): the archive must not ban comments -- the checklist
# explicitly requires "comments detailing the implementation, with references
# to the paper where each step comes from". check_identity_leaks below replaces
# the former comment ban and instead forbids only anonymity-breaking content.
CODE_HOST_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:github|gitlab)\.com/[\w.-]+/[\w.-]+"
    r"|https?://bitbucket\.org/[\w.-]+/[\w.-]+",
    re.IGNORECASE,
)
# TODO/FIXME may carry an owner tag, but only the anonymous placeholder set --
# a real personal handle in a TODO would deanonymise the archive.
ALLOWED_TODO_OWNERS = {"owner", "anon", "anonymous"}
TODO_OWNER_RE = re.compile(r"\b(?:TODO|FIXME)\(([^)]+)\)")
# Files that must carry a module docstring naming the paper section they
# implement. experiments/common/ is the shared-method package (created in later
# phases); every module in it implements a paper equation.
DOCSTRING_REQUIRED_DIRS = ("experiments/common",)
DOCSTRING_CHECKED_SUFFIX = ".py"


def iter_public_files(root: Path):
    for path in root.rglob("*"):
        if any(part in IGNORED_DIR_NAMES for part in path.parts):
            continue
        if path.is_file():
            yield path


def check_layout(errors: list[str]) -> None:
    for relative in REQUIRED_PATHS:
        if not (ROOT / relative).is_file():
            errors.append(f"missing required file: {relative}")


def check_artifacts(errors: list[str]) -> None:
    for path in iter_public_files(ROOT):
        relative = path.relative_to(ROOT)
        lowered = str(relative).replace("\\", "/").lower()
        is_curated_weight = (
            path.suffix.lower() == ".pt"
            and relative.is_relative_to(DIAGNOSTIC_WEIGHT_ROOT)
            and path.name == "model.pt"
        )
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and not is_curated_weight:
            errors.append(f"forbidden generated/data artifact: {relative}")
        if is_curated_weight and path.stat().st_size > 1_000_000:
            errors.append(f"unexpectedly large diagnostic checkpoint: {relative}")
        if any(token in lowered for token in FORBIDDEN_PATH_TOKENS):
            errors.append(f"out-of-scope benchmark path: {relative}")
        if ".git" in relative.parts:
            errors.append(f"nested Git metadata: {relative}")


def check_public_text(errors: list[str]) -> None:
    for path in iter_public_files(ROOT):
        if path.suffix.lower() not in PUBLIC_TEXT_SUFFIXES:
            continue
        relative = path.relative_to(ROOT)
        try:
            content = path.read_text(encoding="utf-8").lower()
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"cannot inspect public text {relative}: {exc}")
            continue
        if any(token in content for token in FORBIDDEN_TEXT_TOKENS):
            errors.append(f"excluded benchmark or assistant marker in {relative}")


def _relative_posix(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def check_identity_leaks(errors: list[str]) -> None:
    # T20: replaces the former comment ban. Comments and docstrings are now
    # welcome (and required by the AAAI checklist); what stays forbidden is
    # anonymity-breaking content -- real code-hosting URLs and personal owner
    # tags. The excluded-benchmark / assistant markers are handled separately
    # by check_public_text via FORBIDDEN_TEXT_TOKENS.
    for path in iter_public_files(ROOT):
        if path.suffix.lower() not in PUBLIC_TEXT_SUFFIXES:
            continue
        relative = _relative_posix(path)
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for match in CODE_HOST_URL_RE.finditer(content):
            line_no = content.count("\n", 0, match.start()) + 1
            errors.append(
                f"code-hosting URL (deanonymising) in {relative}:{line_no}: "
                f"{match.group(0)}"
            )
        for match in TODO_OWNER_RE.finditer(content):
            owner = match.group(1).strip().lower()
            if owner not in ALLOWED_TODO_OWNERS:
                line_no = content.count("\n", 0, match.start()) + 1
                errors.append(
                    f"personal TODO/FIXME owner in {relative}:{line_no}: "
                    f"'{match.group(1).strip()}' (use TODO(owner))"
                )


def check_required_docstrings(errors: list[str]) -> None:
    # T20 acceptance: every module in experiments/common/ (the shared-method
    # package) must carry a module docstring naming the paper section it
    # implements. The directory may not exist yet in early phases; that is fine.
    for required_dir in DOCSTRING_REQUIRED_DIRS:
        base = ROOT / required_dir
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() != DOCSTRING_CHECKED_SUFFIX:
                continue
            if any(part in IGNORED_DIR_NAMES for part in path.parts):
                continue
            if path.name == "__init__.py":
                continue
            relative = _relative_posix(path)
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            except (OSError, SyntaxError, UnicodeDecodeError) as exc:
                errors.append(f"cannot parse {relative}: {exc}")
                continue
            if not ast.get_docstring(tree):
                errors.append(
                    f"missing module docstring naming the paper section: {relative}"
                )


def check_cluster_runs(errors: list[str]) -> None:
    # T25b: every directory that holds a retrieved cluster run must carry a
    # PROVENANCE.txt so no landed artifact is ambiguous about its origin. The
    # root itself is a scaffold (README only) and is exempt; any subdirectory
    # with files must have the provenance stamp.
    base = ROOT / "artifacts" / "cluster_runs"
    if not base.is_dir():
        return
    for directory in base.rglob("*"):
        if not directory.is_dir():
            continue
        if any(part in IGNORED_DIR_NAMES for part in directory.parts):
            continue
        has_files = any(child.is_file() for child in directory.iterdir())
        if has_files and not (directory / "PROVENANCE.txt").is_file():
            relative = _relative_posix(directory)
            errors.append(f"cluster run without PROVENANCE.txt: {relative}")


def check_diagnostics(errors: list[str]) -> None:
    for dataset, expected in EXPECTED_DIAGNOSTIC_COUNTS.items():
        weight_root = ROOT / DIAGNOSTIC_WEIGHT_ROOT / dataset
        result_root = ROOT / DIAGNOSTIC_RESULT_ROOT / dataset
        weights = list(weight_root.rglob("model.pt")) if weight_root.is_dir() else []
        json_files = list(result_root.rglob("*.json")) if result_root.is_dir() else []
        csv_files = list(result_root.rglob("*.csv")) if result_root.is_dir() else []
        observed = {
            "weights": len(weights),
            "json": len(json_files),
            "csv": len(csv_files),
        }
        for kind, count in expected.items():
            if observed[kind] != count:
                errors.append(
                    f"{dataset} diagnostic {kind} count is "
                    f"{observed[kind]}; expected {count}"
                )

        summaries = list(result_root.rglob("summary.json"))
        histories = list(result_root.rglob("history.json"))
        if len(summaries) != expected["weights"]:
            errors.append(
                f"{dataset} summary count is {len(summaries)}; "
                f"expected {expected['weights']}"
            )
        if len(histories) != expected["weights"]:
            errors.append(
                f"{dataset} history count is {len(histories)}; "
                f"expected {expected['weights']}"
            )
        for path in summaries:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if payload.get("dataset") != dataset:
                errors.append(
                    f"diagnostic dataset mismatch in {path.relative_to(ROOT)}"
                )
            if payload.get("seed") != 0:
                errors.append(
                    f"unexpected diagnostic seed in {path.relative_to(ROOT)}"
                )


def check_syntax(errors: list[str]) -> None:
    yaml = None
    try:
        import yaml as yaml_module
        yaml = yaml_module
    except ImportError:
        errors.append("PyYAML is not installed; cannot validate YAML files")

    for path in iter_public_files(ROOT):
        relative = path.relative_to(ROOT)
        try:
            if path.suffix == ".py":
                ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
            elif yaml is not None and path.suffix in {".yaml", ".yml"}:
                with path.open("r", encoding="utf-8") as handle:
                    yaml.safe_load(handle)
            elif path.suffix == ".json":
                with path.open("r", encoding="utf-8") as handle:
                    json.load(handle)
            elif path.suffix == ".csv":
                with path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    if not reader.fieldnames:
                        raise ValueError("CSV has no header")
                    list(reader)
        except (
            OSError, SyntaxError, UnicodeDecodeError, ValueError,
            json.JSONDecodeError, csv.Error,
        ) as exc:
            errors.append(f"invalid {relative}: {exc}")


def main() -> int:
    errors: list[str] = []
    check_layout(errors)
    check_artifacts(errors)
    check_public_text(errors)
    check_identity_leaks(errors)
    check_required_docstrings(errors)
    check_cluster_runs(errors)
    check_diagnostics(errors)
    check_syntax(errors)

    if errors:
        print("Repository validation failed:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("Repository validation passed.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
