"""Verify frozen artifacts and save logs; does not regenerate model predictions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def run_verification(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root / "campaign"):
        raise ValueError("Receipts must be outside the frozen campaign")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.platform(),
              "scope": "Frozen artifact/metric review and unit checks; no new model inference",
              "commands": [], "error": None}
    result = 1
    try:
        manifest = root / "campaign/MANIFEST_SHA256.json"
        report["campaign_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        git = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root),
                              "rev-parse", "HEAD"], capture_output=True, text=True)
        report["git_head"] = git.stdout.strip() if git.returncode == 0 else None
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        commands = [
            ([sys.executable, "-I", "-B", "campaign/verify_campaign.py", "--package", "campaign",
              "--output", str(output / "artifact-receipt.json")], "artifact-check.log"),
            ([sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s",
              "campaign/project/scripts", "-p", "test_metrics.py", "-v"], "unit-tests.log"),
        ]
        for command, log in commands:
            with (output / log).open("x", encoding="utf-8") as stream:
                proc = subprocess.run(command, cwd=root, env=env, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=600)
            # Avoid publishing absolute host interpreter/output paths in the receipt.
            public_command = ["python"] + command[1:]
            public_command = ["<receipt-dir>/artifact-receipt.json" if x == str(output / "artifact-receipt.json")
                              else x for x in public_command]
            report["commands"].append({"argv": public_command, "exit_code": proc.returncode, "log": log})
            if proc.returncode:
                raise RuntimeError("Verification step failed: " + log)
        artifact = json.loads((output / "artifact-receipt.json").read_text())
        if artifact.get("status") != "passed":
            raise RuntimeError("Campaign receipt is not passed")
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != report["campaign_manifest_sha256"]:
            raise RuntimeError("Frozen manifest changed during verification")
        report["status"] = "passed"
        report["artifact_summary"] = artifact
        result = 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["files_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(output.iterdir()) if path.is_file()}
    (output / "verification-run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir or root / "local_runs" / datetime.now(timezone.utc).strftime("verify_%Y%m%dT%H%M%S%fZ")
    return run_verification(root, output)


if __name__ == "__main__":
    sys.exit(main())
