#!/usr/bin/env bash
# =============================================================================
# scripts/make_anon_mirror.sh
#
# Build an anonymized mirror of this repository for double-blind review.
# The REAL repo keeps your identity; this produces a scrubbed copy that is
# safe to publish to an anonymous GitHub repo / anonymous.4open.science.
#
# What it does:
#   1. Clones the committed HEAD of this repo (tracked files only -- no data/,
#      outputs/, paper/, or other git-ignored content comes along).
#   2. Removes .git         -> drops commit authorship + the real 'origin' remote.
#   3. Drops docs/qc/       -> audit reports embed absolute /home/<user> paths
#                             and the QC images were not vetted for anonymity.
#   4. Replaces identity tokens with neutral placeholders:
#        ee-donmoore26762671            -> ee-YOUR_PROJECT_ID
#        /home/moore, Documents/moore   -> /home/USER, Documents/USER
#        "master's thesis"              -> "research project"
#   5. Removes itself from the mirror (this file names the tokens above).
#   6. Verifies no known identity token survives; refuses to finish if one does.
#      The verify list is deliberately WIDER than the replace list above: a
#      token it does not know how to rewrite should abort the build loudly
#      rather than slip into a public double-blind mirror. Add new tokens
#      here first, then decide whether a substitution is safe.
#
# Portable: uses grep + a temp-file sed (no `sed -i`, no NUL/xargs), so it
# behaves identically on macOS (BSD) and Linux (GNU).
#
# Usage:
#   bash scripts/make_anon_mirror.sh [OUTPUT_DIR]
# Default OUTPUT_DIR: ../almeria-greenhouse-anon  (a sibling of this repo)
#
# IMPORTANT: it mirrors the *committed* HEAD, so commit your changes first.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-"$(dirname "$REPO_ROOT")/almeria-greenhouse-anon"}"

echo "Repo:   $REPO_ROOT"
echo "Output: $OUT_DIR"

# The mirror reflects committed HEAD; warn on uncommitted changes.
if [ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]; then
  echo "WARNING: uncommitted changes present -- the mirror reflects the last"
  echo "         commit only. Commit first if you want them included."
fi

# 1. Fresh clone of tracked files at HEAD.
rm -rf "$OUT_DIR"
git clone --quiet "$REPO_ROOT" "$OUT_DIR"

# 2. Drop git history (authorship + real remote).
rm -rf "$OUT_DIR/.git"

# 3. Drop identity-bearing / unvetted content.
rm -rf "$OUT_DIR/docs/qc"
# Maintainer-only workflow doc (describes anonymization; not for reviewers).
rm -f  "$OUT_DIR/docs/DATASET_AND_ANON_WORKFLOW.md"

# 5. Remove this script from the mirror (it names the tokens below).
rm -f "$OUT_DIR/scripts/make_anon_mirror.sh"

# Thesis-only figure scripts: not needed by reviewers, and their docstrings
# cite thesis chapter/section numbers.
rm -f "$OUT_DIR/scripts/make_training_figures.py"
rm -f "$OUT_DIR/scripts/make_forward_figures.py"
rm -f "$OUT_DIR/scripts/make_patch_figure.py"
rm -f "$OUT_DIR/scripts/make_seed_dotplot.py"
rm -f "$OUT_DIR/scripts/fetch_wandb_metrics.py"

# 4. Token replacements.
#    Portable in-place edit: find text files containing <pattern> (grep -I skips
#    binaries), then rewrite each via a temp file. No `sed -i` (GNU/BSD differ)
#    and no NUL/xargs (BSD grep -Z tripped that up).
repl() {  # repl <grep-pattern> <sed-expr>
  grep -rlI "$1" "$OUT_DIR" 2>/dev/null | while IFS= read -r f; do
    sed "$2" "$f" > "$f.__anon_tmp__" && mv "$f.__anon_tmp__" "$f"
  done || true
}
repl 'ee-donmoore26762671' 's/ee-donmoore26762671/ee-YOUR_PROJECT_ID/g'
repl '/home/moore'         's#/home/moore#/home/USER#g'
repl 'Documents/moore'     's#Documents/moore#Documents/USER#g'
repl "master's thesis"     "s/master's thesis/research project/g"
# Training-host name: distinctive enough to be a deanonymization vector, and it
# tells a reviewer nothing. Appears in code comments, docker-compose and .gitignore.
repl 'baylan'              's/baylan/HOST/g'
# W&B entity: a personal username, and it leaks straight into any metrics file
# fetched from the dashboard. fetch_wandb_metrics.py no longer records it, but
# the token stays here so a future stray occurrence is rewritten, not shipped.
repl 'nickmfoley'          's/nickmfoley/WANDB_USER/g'
repl 'utsacs'              's/utsacs/WANDB_ORG/g'

# Tidy any stray temp files (in case a sed invocation failed mid-run).
find "$OUT_DIR" -name '*.__anon_tmp__' -delete 2>/dev/null || true

# 6. Verify -- refuse to finish if any known identity token survives.
if grep -rnIiE "moore|yanula20|donmoore|donny|donald|baylan|nickmfoley|utsacs|foley|master.?s thesis|(^|[^a-z])thesis" "$OUT_DIR"; then
  echo "ERROR: identity token(s) remain above -- mirror is NOT safe. Aborting." >&2
  exit 1
fi

echo
echo "OK -- anonymized mirror ready and verified clean:"
echo "  $OUT_DIR"
echo
echo "To force-update the anonymous repo from it:"
echo "  cd \"$OUT_DIR\""
echo "  git init -q && git add -A && git commit -q -m \"Anonymized submission\""
echo "  git branch -M main"
echo "  git remote add anon <ANON_GITHUB_REPO_URL>"
echo "  git push --force anon main"
