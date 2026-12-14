"""
Title-rule lookup shared by the taxonomy trainer and inference.

A title rule maps a cleaned section title (optionally paired with a cleaned
article title) to one label. The trainer learns the rules and writes them to
JSON; inference reads that JSON. Both must resolve a title the same way.
"""

from .taxonomy_text import clean_article_title, clean_section_title


def sort_prefix_rules(prefix_rules: dict[str, str]) -> list[tuple[str, str]]:
    """Longest prefix first, so the most specific prefix wins."""
    return sorted(prefix_rules.items(), key=lambda item: len(item[0]), reverse=True)


def resolve_title_rule_label(
    article_title: str,
    section_title: str,
    *,
    article_section_rules: dict[tuple[str, str], str],
    section_rules: dict[str, str],
    prefix_rules_sorted: list[tuple[str, str]],
) -> str | None:
    """Return the rule label for a title: article+section pair, then exact section, then prefix."""
    section_key = clean_section_title(section_title or "")
    if not section_key:
        return None
    article_key = clean_article_title(article_title or "")
    pair_label = article_section_rules.get((article_key, section_key))
    if pair_label is not None:
        return pair_label
    exact_label = section_rules.get(section_key)
    if exact_label is not None:
        return exact_label
    for prefix, prefix_label in prefix_rules_sorted:
        if section_key.startswith(f"{prefix} "):
            return prefix_label
    return None
