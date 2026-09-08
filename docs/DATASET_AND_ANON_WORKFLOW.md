# Dataset & Anonymization Workflow (maintainer reference)

Internal reference for (1) safely testing the dataset-generation targets and
(2) publishing an anonymized mirror for double-blind review.

This file is kept in the **private repo only** — `scripts/make_anon_mirror.sh`
drops it from the anonymous mirror (it describes the anonymization process and
isn't meant for reviewers).

---

## Part 1 — Safe commands to test the dataset targets

Ordered safest → "safe but does real (tiny) work". **None overwrite the
~49 GB dataset.** Run on the host that holds the data + `.env`; `git pull`
there first so it has the new targets.

```bash
# A. Environment sanity (safe)
uv sync                                   # install/verify dependencies
uv run python -c "import almeria; print('almeria OK')"
make help                                 # list every target

# B. Dry-run: print what each target WOULD do, run nothing (safe)
make -n s2
make -n masks
make -n patches
make -n splits
make -n dataset                           # shows masks -> patches -> splits

# C. Inspect the CLI options (safe, read-only)
uv run python -m almeria.labels  --help
uv run python -m almeria.patches --help
uv run python -m almeria.splits  --help

# D. Real work, non-destructive (writes only to /tmp, or nothing)
uv run python -m almeria.io "$ALMERIA_DATA_ROOT/raw/sentinel2/S2_almeria_aug2022.tif"

uv run python -m almeria.labels --quadrant 1058_1 --resolution s2 \
    --mask-dir /tmp/almeria_test_masks --report /tmp/labels_test.json

uv run python -m almeria.patches --dry-run --quadrant 1058_1
```

**Do NOT run as a "test"** — these overwrite the real dataset under
`$ALMERIA_DATA_ROOT/processed/`:

```bash
make masks        # overwrites processed/masks   (~33 MB, quickish)
make patches      # overwrites processed/samples (~49 GB, slow)
make dataset      # full rebuild (masks + patches + splits)
make s2           # re-downloads the Sentinel-2 composite from Earth Engine
# make splits is the exception: cheap + deterministic; safe to run for real.
```

---

## Part 2 — Update -> anonymize -> publish workflow

Two GitHub repos stay in sync: the **private real repo** (has identity; source
of truth) and the **anonymous mirror** (what reviewers see; scrubbed). Never
edit the anonymous one by hand — regenerate it from the real one. Run all of
this from the repo where `origin` and the mirror live.

```bash
# --- 1. REAL REPO -----------------------------------------------------
cd ~/Documents/Claude/Projects/Greenhouses

git status                 # confirm nothing unexpected is staged
git add -A                 # .gitignore covers paper/, Claude outputs/, the zips
git commit -m "describe the change"
git push origin main

# --- 2. BUILD THE MIRROR ----------------------------------------------
bash scripts/make_anon_mirror.sh
# WAIT for: "OK -- anonymized mirror ready and verified clean"
#   WARNING about uncommitted changes -> go back to step 1
#   ERROR -> it found an identity token; fix, recommit, rerun

# --- 3. PUBLISH --------------------------------------------------------
cd ../almeria-greenhouse-anon
git init -q && git add -A && git commit -q -m "Anonymized submission"
git branch -M main
git remote add anon https://github.com/yanula20/almeria-greenhouse-anon
git push --force anon main

# --- 4. Refresh the 4open.science page to see the update. --------------
```

```bash
# If git complains that .git/index.lock exists:
rm -f ~/Documents/Claude/Projects/Greenhouses/.git/index.lock
```

**Why it's shaped this way**

- **Commit before rebuilding (step 1 before 2).** The mirror is built from the
  last *commit*, not the working tree. Skip the commit and your change won't
  appear (that's the "uncommitted changes" warning the script prints).
- **Pushing the real repo is backup / keeping GitHub current.** The mirror
  reads the *local* commit, so it works even before you push.
- **The mirror is rebuilt fresh each time** (`rm -rf` + clone) and has no git
  history — that's why step 3 re-runs `git init` / `git remote add`, and why
  the push is `--force`.

**Gotchas — each of these actually happened (2026-09-07)**

- **`paper/` is gitignored** (`.gitignore`, `/paper/`). Nothing in the thesis or
  the CVPR paper ever reaches either repo. LaTeX changes live only on the Mac
  and in the Overleaf zip. Don't go looking for them in a clone.
- **"Verified clean" is necessary, not sufficient.** The script only checks the
  tokens it knows:
  `moore | yanula20 | donmoore | donny | donald | baylan | master's thesis`.
  It once passed a mirror containing the training-host name in five files, and
  would have passed a script whose docstring contained `~/Documents/donny/...`.
  A new machine name, username, or absolute path will sail straight through.
  **When you add a token, add it in two places** in `make_anon_mirror.sh`: a
  `repl` line (so it gets rewritten) and the final verify regex (so an
  unrewritten one aborts the build). Keep the verify list WIDER than the repl
  list — an unknown token should fail loudly, not slip into a public mirror.
- **Run a manual sweep before publishing anything sensitive.** The script's own
  check is a floor, not a ceiling:
  ```bash
  grep -rnIiE "donny|donald|moore|yanula|baylan|/Users/|/home/[a-z]" ../almeria-greenhouse-anon
  grep -rnIoE "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|ee-[A-Za-z0-9]+" ../almeria-greenhouse-anon | sort -u
  ```
- **One git process at a time in this repo.** Two concurrent git commands (e.g.
  `git add` while something else runs `git status`, which the mirror script does)
  leave a stale `.git/index.lock` and every later command fails until it's
  removed.
- **Hostnames count as identity.** A distinctive machine name plus its GPU spec
  is a fingerprint, and it tells a reviewer nothing. Scrub it.
