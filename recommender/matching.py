"""Title matching engine implementing exact -> prefix -> substring -> fuzzy lookup."""

from __future__ import annotations

import bisect
import difflib
from dataclasses import dataclass, field

from recommender.exceptions import MovieNotFoundError

FUZZY_CUTOFF = 0.6


@dataclass(frozen=True)
class MatchResult:
    """Outcome of resolving a user query against the movie catalog."""

    idx: int
    matched_title: str
    match_type: str  # "exact" | "prefix" | "substring" | "fuzzy"
    alternatives: list[str] = field(default_factory=list)


class TitleMatcher:
    """Fast case-insensitive title matcher backed by a sorted title list for bisect prefix search."""

    def __init__(
        self,
        title_to_idx: dict[str, int],
        display_titles: list[str],
        fuzzy_cutoff: float = FUZZY_CUTOFF,
    ) -> None:
        self._title_to_idx: dict[str, int] = {k.lower(): int(v) for k, v in title_to_idx.items()}
        self._sorted_keys: list[str] = sorted(self._title_to_idx.keys())
        self._display_titles: list[str] = display_titles
        self._fuzzy_cutoff = fuzzy_cutoff

    def _display_for_key(self, lower_key: str) -> str:
        idx = self._title_to_idx[lower_key]
        if 0 <= idx < len(self._display_titles):
            return self._display_titles[idx]
        return lower_key

    def _prefix_keys(self, query_lower: str, limit: int | None = None) -> list[str]:
        start = bisect.bisect_left(self._sorted_keys, query_lower)
        matches: list[str] = []
        for pos in range(start, len(self._sorted_keys)):
            key = self._sorted_keys[pos]
            if not key.startswith(query_lower):
                break
            matches.append(key)
            if limit is not None and len(matches) >= limit:
                break
        return matches

    def _substring_keys(self, query_lower: str, exclude: set[str], limit: int) -> list[str]:
        matches: list[str] = []
        for key in self._sorted_keys:
            if key in exclude:
                continue
            if query_lower in key:
                matches.append(key)
                if len(matches) >= limit:
                    break
        return matches

    def _fuzzy_keys(self, query_lower: str, exclude: set[str], limit: int) -> list[str]:
        candidates = difflib.get_close_matches(
            query_lower,
            self._sorted_keys,
            n=max(limit * 3, limit + len(exclude)),
            cutoff=self._fuzzy_cutoff,
        )
        filtered: list[str] = []
        query_prefix = query_lower[:2]
        for key in candidates:
            if key in exclude:
                continue
            ratio = difflib.SequenceMatcher(None, query_lower, key).ratio()
            # Reject weak false-positive fuzzy matches (e.g. "patasu" -> "athadu")
            # unless the candidate is strongly similar or shares the opening prefix.
            if ratio >= 0.75 or (len(query_prefix) == 2 and key.startswith(query_prefix)):
                filtered.append(key)
                if len(filtered) >= limit:
                    break
        return filtered

    def search(self, query: str, limit: int = 8) -> list[dict[str, object]]:
        """Return up to ``limit`` ordered autocomplete suggestions for ``query``.

        Live autocomplete returns only exact, prefix, and substring matches so
        unrelated titles are never shown as false-positive suggestions while typing.
        """
        query_lower = query.strip().lower()
        if not query_lower or limit < 1:
            return []

        results: list[dict[str, object]] = []
        seen: set[str] = set()

        # 1. Exact match
        if query_lower in self._title_to_idx:
            seen.add(query_lower)
            results.append(
                {
                    "title": self._display_for_key(query_lower),
                    "idx": self._title_to_idx[query_lower],
                    "match_type": "exact",
                }
            )

        # 2. Prefix matches via binary search
        if len(results) < limit:
            for key in self._prefix_keys(query_lower, limit=limit + len(seen)):
                if key in seen:
                    continue
                seen.add(key)
                results.append(
                    {
                        "title": self._display_for_key(key),
                        "idx": self._title_to_idx[key],
                        "match_type": "prefix",
                    }
                )
                if len(results) >= limit:
                    return results

        # 3. Substring matches
        if len(results) < limit:
            needed = limit - len(results)
            for key in self._substring_keys(query_lower, exclude=seen, limit=needed):
                seen.add(key)
                results.append(
                    {
                        "title": self._display_for_key(key),
                        "idx": self._title_to_idx[key],
                        "match_type": "substring",
                    }
                )
                if len(results) >= limit:
                    return results

        return results

    def resolve(self, query: str, max_alternatives: int = 5) -> MatchResult:
        """Resolve a query to the best-matching movie or raise ``MovieNotFoundError``.

        Matching order: exact -> prefix -> substring -> fuzzy.
        When the match is not exact, ``alternatives`` contains related titles for
        display as "did you mean..." options.
        """
        query_lower = query.strip().lower()
        if not query_lower:
            raise MovieNotFoundError(query, suggestions=[])

        # 1. Exact
        if query_lower in self._title_to_idx:
            return MatchResult(
                idx=self._title_to_idx[query_lower],
                matched_title=self._display_for_key(query_lower),
                match_type="exact",
                alternatives=[],
            )

        # Gather ordered candidates per tier.
        prefix_matches = self._prefix_keys(query_lower, limit=max_alternatives + 1)
        if prefix_matches:
            best = prefix_matches[0]
            seen = {best}
            alt_keys = [k for k in prefix_matches[1:] if k not in seen]
            if len(alt_keys) < max_alternatives:
                seen.update(alt_keys)
                alt_keys.extend(
                    self._substring_keys(query_lower, exclude=seen, limit=max_alternatives - len(alt_keys))
                )
            return MatchResult(
                idx=self._title_to_idx[best],
                matched_title=self._display_for_key(best),
                match_type="prefix",
                alternatives=[self._display_for_key(k) for k in alt_keys[:max_alternatives]],
            )

        substring_matches = self._substring_keys(query_lower, exclude=set(), limit=max_alternatives + 1)
        if substring_matches:
            best = substring_matches[0]
            alternatives = [self._display_for_key(k) for k in substring_matches[1 : max_alternatives + 1]]
            return MatchResult(
                idx=self._title_to_idx[best],
                matched_title=self._display_for_key(best),
                match_type="substring",
                alternatives=alternatives,
            )

        fuzzy_matches = self._fuzzy_keys(query_lower, exclude=set(), limit=max_alternatives + 1)
        if fuzzy_matches:
            best = fuzzy_matches[0]
            alternatives = [self._display_for_key(k) for k in fuzzy_matches[1 : max_alternatives + 1]]
            return MatchResult(
                idx=self._title_to_idx[best],
                matched_title=self._display_for_key(best),
                match_type="fuzzy",
                alternatives=alternatives,
            )

        # No matches above cutoff: offer only meaningful fallback suggestions.
        loose_suggestions = self._fuzzy_keys(query_lower, exclude=set(), limit=max_alternatives)
        raise MovieNotFoundError(
            query,
            suggestions=[self._display_for_key(k) for k in loose_suggestions],
        )
