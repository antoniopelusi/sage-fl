import sys
from collections import Counter

from datasets import load_dataset

_WIDTH = 70


def main():
    if len(sys.argv) not in (2, 3, 4):
        raise SystemExit("Usage: value_counts.py <org/dataset> [split] [top]")
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) >= 3 else "train"
    top = int(sys.argv[3]) if len(sys.argv) == 4 else 10
    ds = load_dataset(name, split=split)
    rows = len(ds)

    print("===========================| ValueCounts started...\n")
    print(f"  {'dataset':<22}: {name}")
    print(f"  {'split':<22}: {split}")
    print(f"  {'rows':<22}: {rows}")
    print(f"  {'top':<22}: {top}\n")
    for field in ds.column_names:
        counts = Counter(ds[field])
        print(f"  {field:<22}: {len(counts)} unique")
        for value, n in counts.most_common(top):
            text = str(value).replace("\n", " ")
            if len(text) > _WIDTH:
                text = text[: _WIDTH - 3] + "..."
            print(f"    {n:>8}  {100 * n / rows:>6.2f}%  {text}")
        print()
    print("===========================| ValueCounts completed.")


if __name__ == "__main__":
    main()
