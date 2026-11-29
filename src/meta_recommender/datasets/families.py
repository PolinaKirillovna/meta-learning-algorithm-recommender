"""Dataset families: grouping near-duplicate OpenML datasets.

Many archive datasets are variants of one source: all ``fri_c*`` sets come from
the Friedman generator, ``volcanoes-a*``/``volcanoes-e*`` from one volcano
imaging study, ``autoUniv-au*`` from the autoUniv generator, and several names
appear in multiple sizes or versions (two ``lymph`` ids, three ``kc`` ids).
Evaluating the meta-learner with plain K-fold lets one variant sit in the
training fold while its sibling sits in the test fold — near-duplicate leakage
that inflates meta-accuracy. Every dataset therefore gets a ``family`` id, and
the headline protocol groups cross-validation folds by family.

The archive manifest names are already punctuation/digit-stripped (e.g.
``fri_c3_100_50`` appears as ``fric``), which conveniently merges most size and
version variants; the rules below collapse the remaining generator aliases.
"""

from __future__ import annotations

import re
from pathlib import Path

GENERATOR_PREFIXES: tuple[tuple[str, str], ...] = (
    ("fric", "friedman"),  # fri_c<fold>_<rows>_<features> Friedman generator variants
    ("fri_c", "friedman"),
    ("autouniv", "autouniv"),  # autoUniv-au<N>-<rows>
    ("volcanoes", "volcanoes"),  # volcanoes-a*/b*/d*/e* imaging sets
    ("piechart", "piechart"),  # PieChart1..4
    ("pizzacutter", "pizzacutter"),  # PizzaCutter1..3
    ("mfeat", "mfeat"),  # mfeat-fourier/karhunen/pixel/... same digit images
    ("monksproblems", "monks"),  # monks-problems-1/2/3
    ("bng", "bng"),
)
RELATION_PATTERN = re.compile(r"^\s*@relation\s+'?\"?([^'\"]+?)'?\"?\s*$", re.IGNORECASE)
MAX_HEADER_LINES = 2000


def family_of(archive_name: str) -> str:
    """Return the family id for an archive-manifest dataset name.

    The input is the (already punctuation-stripped) ``name`` column of the
    course archive's ``data.csv``; identical names therefore already share a
    family, and this function only collapses known generator aliases.
    """
    normalized = re.sub(r"[^a-z0-9]", "", archive_name.strip().lower())
    for prefix, family in GENERATOR_PREFIXES:
        bare_prefix = re.sub(r"[^a-z0-9]", "", prefix)
        if normalized.startswith(bare_prefix):
            return family
    return normalized


def read_relation_name(arff_path: Path) -> str | None:
    """Return the original dataset name from the ARFF ``@relation`` header."""
    try:
        with arff_path.open(encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle):
                if line_number > MAX_HEADER_LINES:
                    return None
                match = RELATION_PATTERN.match(line)
                if match:
                    return match.group(1).strip()
    except OSError:
        return None
    return None
