# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Removed
- Root-level status documents (`*_SUMMARY.md`, `*_FIX.md`, `*_COMPLETE.md`, ...),
  `pyiron_core/EXECUTOR_IMPLEMENTATION.md` and `pyiron_core/REMOTE_EXECUTION.md`.
- Debug scripts and stray artefacts at the repository root.
- The generated mkdocs output `site/` is no longer tracked (now in `.gitignore`).
- Notebook data: `notebooks/data/mgca.pckl.tgz` (40 MB), the LAMMPS `dump.out` files.

### Changed
- `.gitignore` no longer ignores `*.json` globally (JSON is a workflow save format).
