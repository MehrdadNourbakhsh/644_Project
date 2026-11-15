"""
404 analysis module for checking if GitHub repositories and users still exist.
"""

import json
import requests
from pathlib import Path


def run_404_analysis(report_data, not_found_dir, report_id):
    """
    Run 404 analysis to check if GitHub repositories and users still exist.
    
    Args:
        report_data (dict): Report data containing repo names and user logins
        not_found_dir (Path): Directory to store 404 analysis results
        report_id (str): ID of the report being processed
    """
    print(f"Running 404 analysis for report {report_id}...")
    
    # Ensure the 404 results directory exists
    not_found_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = not_found_dir / '404_results.jsonl'
    
    unique_repos = report_data['repo_name']
    unique_users = report_data['actor_login']
    
    print(f"Found {len(unique_repos)} unique repositories and {len(unique_users)} unique users to check")
    
    with open(output_file, 'w') as f:
        # Check repositories
        print("Checking repositories...")
        for repo_name in unique_repos:
            repo_url = f"https://github.com/{repo_name}"
            try:
                response = requests.get(repo_url, timeout=10)
                result = {
                    'repo_name': repo_name,
                    'repo_url': repo_url,
                    'repo_status': response.status_code
                }
                f.write(json.dumps(result) + '\n')
                f.flush()
            except requests.RequestException as e:
                result = {
                    'repo_name': repo_name,
                    'repo_url': repo_url,
                    'repo_status': f"Error: {str(e)}"
                }
                f.write(json.dumps(result) + '\n')
                f.flush()
        
        # Check users
        print("Checking users...")
        for actor_login in unique_users:
            user_url = f"https://github.com/{actor_login}"
            try:
                response = requests.get(user_url, timeout=10)
                result = {
                    'actor_login': actor_login,
                    'user_url': user_url,
                    'user_status': response.status_code
                }
                f.write(json.dumps(result) + '\n')
                f.flush()
            except requests.RequestException as e:
                result = {
                    'actor_login': actor_login,
                    'user_url': user_url,
                    'user_status': f"Error: {str(e)}"
                }
                f.write(json.dumps(result) + '\n')
                f.flush()
    
    print(f"404 analysis completed for report {report_id}. Results saved to {output_file}")
