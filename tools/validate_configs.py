"""validate_configs.py - Flag config keys that the code never reads.

For each experiment, this scans the Python sources for every config-access
pattern (cfg.get("k"), getattr(cfg, "k"), cfg["k"], cfg.k, base.get("k"), ...)
to build the set of keys the code actually consumes, then reports any key in
that experiment's YAML configs that is read nowhere. Broad capture is
deliberate: over-counting a key as "read" only risks missing an unused key,
never falsely flagging a used one.

Structural keys (experiment/type/sweep/name/dataset/...) are allow-listed.

Run standalone:
    python tools/validate_configs.py            # informational (always exit 0)
    python tools/validate_configs.py --strict   # exit 1 if any unused key
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIG_CODE_MAP = [
    ("experiments/modelnet/configs", "experiments/modelnet"),
    ("artifacts/source_diagnostics/configs", "experiments/modelnet"),
    ("experiments/s3dis/configs", "experiments/s3dis"),
    ("experiments/shapenetpart/configs", "experiments/shapenetpart"),
    ("experiments/foveated_imagenet100/configs", "experiments/foveated_imagenet100"),
]

STRUCTURAL_KEYS = {
    "experiment", "type", "sweep", "name", "dataset", "device", "ckpt_dir",
    "log_dir", "source_ckpt", "severities", "corruption", "temperature_scaling",
    "force_steps", "seeds", "modality", "num_categories", "warm_start_from",
}

ACCESS_PATTERNS = [
    re.compile(r"\.get\(\s*[\"'](\w+)[\"']"),
    re.compile(r"getattr\(\s*[^,]+,\s*[\"'](\w+)[\"']"),
    re.compile(r"\[\s*[\"'](\w+)[\"']\s*\]"),
    re.compile(r"\bcfg\.(\w+)"),
    re.compile(r"\bself\.cfg\.(\w+)"),
    re.compile(r"\bconfig\.(\w+)"),
]


def read_keys_for(code_root: Path) -> set[str]:
    keys: set[str] = set()
    for py in code_root.rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        try:
            text = py.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for pat in ACCESS_PATTERNS:
            keys.update(pat.findall(text))
    return keys


def config_keys(payload) -> set[str]:
    keys: set[str] = set()
    if isinstance(payload, dict):
        keys.update(str(k) for k in payload)
        sweep = payload.get("sweep")
        if isinstance(sweep, list):
            for entry in sweep:
                if isinstance(entry, dict):
                    keys.update(str(k) for k in entry)
    return keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any unused key is found")
    args = ap.parse_args()
    try:
        import yaml
    except ImportError:
        print("PyYAML not installed; cannot validate configs")
        return 1

    errors: list[str] = []
    for cfg_glob, code_rel in CONFIG_CODE_MAP:
        cfg_root = ROOT / cfg_glob
        if not cfg_root.is_dir():
            continue
        read = read_keys_for(ROOT / code_rel) | STRUCTURAL_KEYS
        for cfg_path in sorted(cfg_root.rglob("*.yaml")):
            try:
                payload = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                errors.append(f"cannot load {cfg_path.relative_to(ROOT)}: {exc}")
                continue
            unused = sorted(config_keys(payload) - read)
            for key in unused:
                rel = str(cfg_path.relative_to(ROOT)).replace("\\", "/")
                errors.append(f"unused config key '{key}' in {rel}")

    if errors:
        header = ("Config validation failed:" if args.strict
                  else "Config validation - unused keys (informational):")
        print(header)
        for e in errors:
            print(f"  - {e}")
        return 1 if args.strict else 0
    print("Config validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
