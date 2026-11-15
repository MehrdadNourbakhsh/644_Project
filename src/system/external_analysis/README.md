# External Analysis Helpers

This directory contains small wrappers around external validation and
availability checks. Credentials and generated outputs are not included in the
public release.

| File | Purpose |
| --- | --- |
| `README.md` | This directory guide. |
| `__init__.py` | Exposes VirusTotal, Wayback, and 404 helper entry points. |
| `virustotal_analysis.py` | Runs VirusTotal checks over ground-truth report data. |
| `wayback_analysis.py` | Runs Wayback Machine checks over ground-truth report data. |
| `not_found_analysis.py` | Records GitHub repository/user not-found results for availability analysis. |
