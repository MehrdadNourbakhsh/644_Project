"""
VirusTotal analysis module for processing ground truth data.
"""

from pathlib import Path
from virustotal_integration import VirusTotalAPI


def run_virustotal_analysis(ground_truth_dir, vt_dir, report_id):
    """
    Run VirusTotal analysis for a given report.
    
    Args:
        ground_truth_dir (Path): Directory containing ground truth data
        vt_dir (Path): Directory to store VirusTotal results
        report_id (str): ID of the report being processed
    """
    print(f"Running VirusTotal analysis for report {report_id}...")
    
    # Ensure the VirusTotal directory exists
    vt_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize VirusTotal API
    vt_api = VirusTotalAPI()
    
    # Process the ground truth data
    vt_api.process_ground_truth(ground_truth_dir, vt_dir)
    
    print(f"VirusTotal analysis completed for report {report_id}")
