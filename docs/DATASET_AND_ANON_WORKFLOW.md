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
cd <repo>

# 1. COMMIT the change to the real repo (identity stays here; that's fine).
git add <files you changed>
git commit -m "describe the change"

# 2. PUSH the real repo to GitHub (keeps the private repo current).
git push origin main

# 3. REBUILD the anonymized mirror from your latest commit.
#    Clones committed HEAD, strips .git, drops docs/qc + this workflow doc,
#    replaces identity tokens, and REFUSES to finish unless it verifies clean.
bash scripts/make_anon_mirror.sh          # wait for "verified clean"

# 4. PUBLISH the mirror (force, because it's a fresh copy each time).
cd ../almeria-greenhouse-anon
git init -q && git add -A && git commit -q -m "Anonymized submission"
git branch -M main
git remote add anon <YOUR_ANON_GITHUB_REPO_URL>   # or: git remote set-url anon <URL>
git push --force anon main

# 5. Refresh the 4open.science page to see the update.
```

**Why it's shaped this way**

- **Commit before rebuilding (step 1 before 3).** The mirror is built from the
  last *commit*, not the working tree. Skip the commit and your change won't
  appear (that's the "uncommitted changes" warning the script prints).
- **Step 2 (push real) is backup / keeping GitHub current.** The mirror in
  step 3 reads the *local* commit, so it works even before you push.
- **The mirror is rebuilt fresh each time** (`rm -rf` + clone) and has no git
  history — that's why step 4 re-runs `git init` / `git remote add`, and why
  the push is `--force`.
- **Safe by construction.** The script aborts if any identity token survives,
  so a bad mirror can never reach the push step.
