"""
External analysis modules for processing ground truth data.

This package contains modules for:
- VirusTotal analysis
- Wayback Machine analysis  
- 404 analysis (checking if GitHub repos/users still exist)
"""

from .virustotal_analysis import run_virustotal_analysis
from .wayback_analysis import run_wayback_analysis
from .not_found_analysis import run_404_analysis

__all__ = [
    'run_virustotal_analysis',
    'run_wayback_analysis', 
    'run_404_analysis'
]
