import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYN_DIR = PROJECT_ROOT / "data" / "synthetics"


def _count(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    reasons = Counter(d["reason"] for d in data["discarded"])
    return {
        "records": len(data["records"]),
        "orig": reasons["duplicate_original"],
        "synth": reasons["duplicate_synthetic"],
        "discarded": len(data["discarded"]),
    }


def main():
    files = sorted(SYN_DIR.glob("*.json")) if SYN_DIR.is_dir() else []
    if not files:
        print(f"skip: no synthetic files found in {SYN_DIR}")
        return

    print("===========================| CountDups started...\n")
    print(f"  {'synthetics':<22}: {SYN_DIR}")
    print(f"  {'files':<22}: {len(files)}\n")
    print(
        f"  {'synthetic':<48} {'records':>8} {'discarded':>10} {'orig':>8} {'synth':>8}"
    )

    total = Counter()
    for path in files:
        try:
            c = _count(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"  {path.stem:<48} skip ({type(e).__name__}: {e})")
            continue
        print(
            f"  {path.stem:<48} {c['records']:>8} {c['discarded']:>10}"
            f" {c['orig']:>8} {c['synth']:>8}"
        )
        total.update(c)

    print(
        f"\n  {'TOTAL':<48} {total['records']:>8} {total['discarded']:>10}"
        f" {total['orig']:>8} {total['synth']:>8}"
    )
    print("\n  records   : valid records kept in the file")
    print("  discarded : all discarded records (any reason)")
    print("  orig      : discarded as duplicate_original (equal to a training record)")
    print("  synth     : discarded as duplicate_synthetic (repeated among synthetic records)")
    print("\n===========================| CountDups completed.")


if __name__ == "__main__":
    main()
