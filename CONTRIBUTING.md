# Contributing to ScriptBox

ScriptBox turns a screenplay into a verified storyboard. We welcome contributions from both **filmmakers** and **engineers**.

## For filmmakers & story artists

You do not need to write code to improve ScriptBox:

- **Report continuity or framing bugs:** tell us what the script called for, what the storyboard did instead, and why it breaks visual storytelling.
- **Suggest cinematography & beat rules:** shot sizes, lens conventions, dialogue coverage rules, or wardrobe continuity edge cases.
- **Improve the studio workflow:** friction in the editor, review board (`/feedback`), or 8-step storyboard wizard.

> **Please do not paste real screenplay pages, likeness photos, or API keys into public issues.** Describe the scene generically or use a short fictional example.

---

## For engineers & agent builders

### Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp .env.example .env
python server.py
```

If `python` or `pip` resolves outside the virtualenv, invoke `.venv/bin/python` directly.

Open `http://127.0.0.1:8765/` for the studio and `http://127.0.0.1:8765/landing` for the architecture overview.

### Useful development flags in `.env`

| Flag | Purpose |
|------|---------|
| `SCRIPTBOX_OFFLINE=1` | Run the full storyboard, review, and video pipeline with zero API calls or spend. |
| `SCRIPTBOX_EXECUTION_DUMPS=1` | Dump each stage's inputs, outputs, prompts, and media to a local debug folder (gitignored; local debugging only). |

### Where to start

The codebase is split by domain rather than framework layers:

| Area | What it owns |
|------|--------------|
| HTTP entry | FastAPI app, optional Basic auth gate, HTML pages, guide routes, API router mounts |
| `writing/` | Deterministic PDF geometry parsing, Check-import suggestions, versioned drafts, ReportLab PDF export, editor UI |
| `storyboard/` | Whole-script analysis, deterministic breakdown, wardrobe, look capture, per-beat planner, prompt compiler, generation & verification loop, review board, voices, motion |
| Shared playbooks | Story-agnostic JSON rules for cinematography, lenses, blocking, physics, and generation policy |

Screenplay-specific notes are generated locally per project inside the gitignored data directory and must never enter shared playbooks.

Deep references: [Architecture](docs/ARCHITECTURE.html) · [System & API](docs/CODE_MAP.html).

### Running tests

```bash
.venv/bin/python -m unittest discover -s tests
```

All 379 tests run offline using patched providers and a fictional demo fixture (*The Midnight Run*).

### Architectural invariants to preserve

1. **No private story data in git:** never put real film titles, character names, likenesses, or scripts into playbooks, docs, or tests.
2. **Never auto-accept unverified pixels:** an image API response is a candidate until verification passes or a human accepts it.
3. **Keep model edits bounded:** beat planners can suggest staging and framing, not rewrite dialogue or add characters, plot events, or costumes.
4. **Never log or persist credentials:** keys are read from environment variables at call time only and never written to receipts or audit logs.
5. **Respect single-worker & atomic-write patterns:** use atomic JSON/byte helpers and existing per-project locks.

### Good first contributions

- Screenplay importers (Fountain, Final Draft `.fdx`) or PDF import edge cases with unit tests
- Editor & review-board UX polish (keyboard shortcuts, accessibility, empty states)
- Generic playbook improvements (shot vocabulary, lens choices, physical continuity rules)
- Wiring an additional image provider behind the existing brief + verifier interface
- Fictional regression fixtures that pin prompt or verification behavior

### Pull request checklist

- [ ] `.venv/bin/python -m unittest discover -s tests` passes cleanly
- [ ] Focused diff covering one concern (plain Python, vanilla HTML/CSS/JS)
- [ ] Manually verified the affected UI/API flow locally
- [ ] Updated `README.md` or the System & API guide if setup, env vars, or HTTP routes changed
- [ ] Verified `git status` contains no `.env*` (other than `.env.example`), virtualenvs, private project data, scripts, images, audio, video, or local editor state

### Commit messages

Use clear, imperative messages explaining *why*:

```text
Keep dialogue beats when an action line has no drawable change
Reject candidate still when required speaker is off camera
```

## License

By contributing, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).
