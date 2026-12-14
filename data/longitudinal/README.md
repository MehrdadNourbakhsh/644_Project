# Longitudinal Data

This directory contains the longitudinal-study metrics, selected sampled
manifests, VirusTotal-derived outputs, and released file-content payloads for
periods P2 and P3. The file-content payloads are the compressed
`*_root_readmes.tar.zst` archives, which contain root README files extracted
from the sampled ZIP artifacts. The full downloaded ZIP cache is not part of
the public release.

Each released longitudinal period has two root-README payload archives: one for
GitHub release-asset ZIPs, and one for ZIP links found inside repository
READMEs.

| File | Contents |
| --- | --- |
| `README.md` | This longitudinal-data guide. |
| `period_retrain_baseline_vs_retrain_weekly.csv` | Weekly baseline-vs-retrained metrics. |
| `period_retrain_pr_two_days_summary.json` | Two-day precision/recall summary for period retraining. |
| `period_retrain_two_day_eval_plan.json` | Two-day evaluation plan metadata. |
| `sampled_7day_selected_zip_manifest.jsonl` | Manifest for sampled 7-day ZIP/README artifacts. |
| `sampled_7day_p2_readme_vt.jsonl` | Period P2 README VirusTotal labels/results. |
| `sampled_7day_p2_release_ch_vt.jsonl` | Period P2 release ClickHouse/VirusTotal results. |
| `sampled_7day_p2_release_manifest_vt.jsonl` | Period P2 release manifest VirusTotal results. |
| `sampled_7day_p3_readme_vt.jsonl` | Period P3 README VirusTotal labels/results. |
| `sampled_7day_p3_release_ch_vt.jsonl` | Period P3 release ClickHouse/VirusTotal results. |
| `sampled_7day_p3_release_manifest_vt.jsonl` | Period P3 release manifest VirusTotal results. |
| `stratified_834_zip_p2_1025_1208_repos.parquet` | Period P2 stratified repository sample. |
| `stratified_834_zip_p2_1025_1208_repos_sample_summary.json` | Summary for the P2 stratified repository sample. |
| `stratified_833_zip_p3_1209_0122_repos.parquet` | Period P3 stratified repository sample. |
| `stratified_833_zip_p3_1209_0122_repos_sample_summary.json` | Summary for the P3 stratified repository sample. |
| `sampled_7day_p2_release_zip_root_readmes.tar.zst` | Compressed P2 root README payloads from GitHub release ZIP assets. |
| `sampled_7day_p3_release_zip_root_readmes.tar.zst` | Compressed P3 root README payloads from GitHub release ZIP assets. |
| `sampled_7day_p2_readme_zip_root_readmes.tar.zst` | Compressed P2 root README payloads from ZIP links found in repository READMEs. |
| `sampled_7day_p3_readme_zip_root_readmes.tar.zst` | Compressed P3 root README payloads from ZIP links found in repository READMEs. |
