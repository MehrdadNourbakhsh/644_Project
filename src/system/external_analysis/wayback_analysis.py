"""
Wayback Machine analysis module for processing ground truth data.
"""

from pathlib import Path
from wayback_integration import WaybackMachineAPI


def run_wayback_analysis(ground_truth_dir, wayback_dir, report_id):
    """
    Run Wayback Machine analysis for a given report.
    
    Args:
        ground_truth_dir (Path): Directory containing ground truth data
        wayback_dir (Path): Directory to store Wayback Machine results
        report_id (str): ID of the report being processed
    """
    print(f"Running Wayback Machine analysis for report {report_id}...")
    
    # Ensure the Wayback directory exists
    wayback_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize Wayback Machine API
    wayback_api = WaybackMachineAPI()
    
    # Process the ground truth data
    wayback_api.process_ground_truth(ground_truth_dir, wayback_dir)
    
    print(f"Wayback Machine analysis completed for report {report_id}")
