import json
import sys

from datasets import load_dataset


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: unique_values.py <org/dataset> [split]")
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) == 3 else "train"
    ds = load_dataset(name, split=split)
    rows = len(ds)

    print("===========================| UniqueValues started...\n")
    print(f"  {'dataset':<22}: {name}")
    print(f"  {'split':<22}: {split}")
    print(f"  {'rows':<22}: {rows}\n")
    for field in ds.column_names:
        values = ds[field]
        unique = len({v for v in values if v is not None})
        nulls = values.count(None)
        longest = max(len(str(v)) for v in values)
        print(
            f"  {field:<22}: {unique:>8} unique  {100 * unique / rows:>6.1f}% of rows  {nulls:>8} nulls  {longest:>8} max chars"
        )
    longest_record = max(len(json.dumps(r, ensure_ascii=False)) for r in ds)
    print(f"\n  {'longest record':<22}: {longest_record} chars (~chars/3 tokens)")
    print("\n===========================| UniqueValues completed.")


if __name__ == "__main__":
    main()
