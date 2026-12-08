"""Fetch the pinned LingBot-Map source and apply the Android port changes."""

import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_URL = "https://github.com/Robbyant/lingbot-map.git"
UPSTREAM_COMMIT = "d35a78c3c90c80fee3bbbdb2935911d48a9fe480"
PATCH = ROOT / "tools/lingbot-map-android.patch"


def git(folder, *args, **options):
    return subprocess.run(["git", "-C", str(folder), *map(str, args)], check=True, **options)


def apply_port(folder):
    commit = git(folder, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    if commit != UPSTREAM_COMMIT:
        raise SystemExit(f"Expected upstream commit {UPSTREAM_COMMIT}, found {commit} in {folder}.")
    try:
        git(folder, "apply", "--reverse", "--check", PATCH, capture_output=True)
    except subprocess.CalledProcessError:
        git(folder, "apply", PATCH)


def main():
    destination = ROOT / "upstream"
    if destination.exists():
        apply_port(destination)
    else:
        with tempfile.TemporaryDirectory(prefix=".upstream-", dir=ROOT) as temp:
            checkout = Path(temp) / "checkout"
            checkout.mkdir()
            git(checkout, "init", "--quiet")
            git(checkout, "remote", "add", "origin", UPSTREAM_URL)
            git(checkout, "config", "remote.origin.promisor", "true")
            git(checkout, "config", "remote.origin.partialclonefilter", "blob:none")
            git(checkout, "fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", UPSTREAM_COMMIT)
            git(checkout, "sparse-checkout", "set", "--cone", "lingbot_map")
            git(checkout, "checkout", "--quiet", "--detach", UPSTREAM_COMMIT)
            apply_port(checkout)
            checkout.rename(destination)
    print(f"LingBot-Map source ready at {destination}")


if __name__ == "__main__":
    main()
