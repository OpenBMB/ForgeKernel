"""Plugin contract checks, usable without an agent or a task."""

import argparse
import json
import sys

from .manager import HardwareManager
from .shared import require


def validate_plugin(name, level="static", *, device=None, arch=None, language=None):
    require(level in ("static", "worker", "device"), "unknown validation level")
    manager = HardwareManager(name)
    desc = manager._rpc("describe")["descriptor"]
    checks = []
    for target in desc["targets"]:
        if arch and target["arch"] != arch or language and target["language"] != language:
            continue
        plan, _ = manager.resolve(target["language"], target["arch"], freeze=level != "static")
        result = dict(target=plan["target"], release=plan["release"], status="passed")
        if level == "device":
            require(
                device and arch and language, "device tests require --device, --arch and --language"
            )
            result.update(manager.preflight(plan, device, test=True))
        result["readiness"] = {
            "static": "resolvable",
            "worker": "worker_ready",
            "device": "device_ready",
        }[level]
        checks.append(result)
    require(checks, "no matching targets")
    return checks


def main(argv):
    parser = argparse.ArgumentParser(prog="forge")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-hardware", action="store_true")
    group.add_argument("--check-hardware")
    group.add_argument("--test-hardware")
    parser.add_argument("--level", choices=("static", "worker", "device"), default="static")
    for arg in ("device", "arch", "language"):
        parser.add_argument("--" + arg)
    args = parser.parse_args(argv)
    try:
        if args.list_hardware:
            for name, sources in sorted(HardwareManager.discover().items()):
                state = (
                    "conflict"
                    if len(sources) > 1
                    else sources[0]
                    if sources[0] in ("disabled", "invalid", "built-in", "missing entry point")
                    else "discovered"
                )
                print(name, state, ", ".join(sources) if state != sources[0] else "")
            return 0
        name = args.check_hardware or args.test_hardware
        if name == "nvidia":
            parser.error("the built-in NVIDIA path does not use the external plugin protocol")
        data = validate_plugin(
            name,
            "worker" if args.check_hardware else args.level,
            device=args.device,
            arch=args.arch,
            language=args.language,
        )
        if args.check_hardware:
            data = dict(targets=data, devices=list(HardwareManager(name).inventory().values()))
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, TypeError) as exc:
        print(f"[forge] hardware: {exc}", file=sys.stderr)
        return 2
