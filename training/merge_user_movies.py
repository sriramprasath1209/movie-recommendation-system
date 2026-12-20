"""Merge the user-supplied 111-movie dataset with the existing TMDB-shaped sample CSV.

Overlapping titles retain their existing TMDB-shaped metadata (rating, vote_count,
studios, countries, imdb_id) and are enriched with the user-supplied ``director``,
``cast``, and merged ``keywords``. New titles are appended with ``status="Released"``
and unrated ``vote_average=0.0`` / ``vote_count=0`` so no ratings are fabricated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.features import parse_list_field  # noqa: E402

SAMPLE_CSV = PROJECT_ROOT / "data" / "sample" / "tmdb_sample.csv"
USER_CSV = PROJECT_ROOT / "data" / "sample" / "user_movies_111.csv"
SOUTH_CSV = PROJECT_ROOT / "data" / "sample" / "south_indian_movies.csv"
SOUTH_EXTRA_CSV = PROJECT_ROOT / "data" / "sample" / "south_indian_movies_extra.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "sample" / "combined_movies.csv"


def _merge_unique(first: list[str], second: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in (*first, *second):
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(item.strip())
    return merged


def merge_datasets(sample_path: Path, user_path: Path, output_path: Path) -> tuple[int, int, int]:
    """Merge ``user_path`` into ``sample_path`` and write the combined CSV to ``output_path``."""
    base_df = pd.read_csv(sample_path)
    user_df = pd.read_csv(user_path)

    for col in ("director", "cast"):
        if col not in base_df.columns:
            base_df[col] = ""
        base_df[col] = base_df[col].where(base_df[col].notna(), "").astype(str)

    base_index_by_key: dict[str, int] = {}
    # Prefer the row with the most votes when duplicates exist in base_df.
    for idx, row in base_df.sort_values("vote_count", ascending=False).iterrows():
        key = str(row["title"]).strip().lower()
        if key not in base_index_by_key:
            base_index_by_key[key] = int(idx)

    enriched_count = 0
    new_rows: list[dict[str, object]] = []

    for _, urow in user_df.iterrows():
        title = str(urow["title"]).strip()
        key = title.lower()
        director = str(urow.get("director") or "").strip()
        cast = str(urow.get("cast") or "").strip()
        user_keywords = parse_list_field(urow.get("keywords"))
        user_genres = parse_list_field(urow.get("genres"))

        if key in base_index_by_key:
            bidx = base_index_by_key[key]
            base_df.at[bidx, "director"] = director
            base_df.at[bidx, "cast"] = cast
            existing_kw = parse_list_field(base_df.at[bidx, "keywords"])
            merged_kw = _merge_unique(existing_kw, user_keywords)
            base_df.at[bidx, "keywords"] = json.dumps([{"name": k} for k in merged_kw])
            enriched_count += 1
        else:
            year_val = int(urow["year"])
            new_rows.append(
                {
                    "title": title,
                    "overview": str(urow.get("overview") or "").strip(),
                    "tagline": "",
                    "genres": json.dumps([{"name": g} for g in user_genres]),
                    "keywords": json.dumps([{"name": k} for k in user_keywords]),
                    "production_companies": "",
                    "production_countries": "",
                    "director": director,
                    "cast": cast,
                    "release_date": f"{year_val:04d}-01-01",
                    "status": "Released",
                    "vote_average": 0.0,
                    "vote_count": 0,
                    "poster_path": "",
                    "imdb_id": "",
                }
            )

    if new_rows:
        combined = pd.concat([base_df, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        combined = base_df

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    return len(combined), enriched_count, len(new_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge a supplemental movie CSV into a base TMDB-shaped CSV.")
    parser.add_argument("--base", type=Path, default=SAMPLE_CSV, help="Base CSV path.")
    parser.add_argument(
        "--add",
        type=Path,
        action="append",
        dest="additions",
        help="Supplemental CSV path to merge (may be passed multiple times).",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV, help="Merged output CSV path.")
    args = parser.parse_args(argv)

    additions = args.additions or [p for p in (USER_CSV, SOUTH_CSV, SOUTH_EXTRA_CSV) if p.exists()]
    current_base = args.base
    total_enriched = 0
    total_added = 0
    total_rows = 0

    for add_path in additions:
        total_rows, enriched, added = merge_datasets(current_base, add_path, args.output)
        total_enriched += enriched
        total_added += added
        current_base = args.output
        print(f"Merged {add_path.name} | enriched={enriched} | newly_added={added}")

    print(
        f"Final merged dataset -> {args.output} | "
        f"total_raw_rows={total_rows} | total_enriched={total_enriched} | total_added={total_added}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
