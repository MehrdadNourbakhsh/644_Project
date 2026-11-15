import json
import orjson
import os
import logging
import requests
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)



def fetch_and_save_commit(commit_sha, repo_name, output_dir):
    output_file = output_dir / f"{commit_sha}.json"
    if output_file.exists():
        logger.info(f"Skipping existing commit {commit_sha}")
        return
    url = f"https://api.github.com/repos/{repo_name}/commits/{commit_sha}"
    attempt = 0
    max_attempts = 100
    while attempt < max_attempts:
        try:
            logger.info(f"Fetching {commit_sha} from {repo_name}, attempt {attempt+1}")
            response = requests.get(url, headers=GITHUB_HEADERS)
            response.raise_for_status()
            with open(output_file, 'w') as f:
                json.dump(response.json(), f, indent=2)
            logger.info(f"Saved commit {commit_sha} to {output_file}")
            return
        except requests.exceptions.HTTPError as e:
            if response.status_code == 403:
                print(response.text)
                if "rate limit" in response.text:
                    logger.error(f"GitHub API 403 for {commit_sha}: {str(e)}. Waiting 60 seconds before retry. Attempt {attempt+1}/{max_attempts}")
                    attempt += 1
                    if attempt < max_attempts:
                        time.sleep(60)
                        continue
                else:
                    with open(output_file, 'w') as f:
                        json.dump({
                            'sha': commit_sha,
                            'repo_name': repo_name,
                            'error': response.json()["message"],
                            'message': str(e)
                        }, f, indent=2)
            else:
                logger.warning(f"GitHub API error for {commit_sha}: {str(e)}. Writing file.")
                with open(output_file, 'w') as f:
                    json.dump({
                        'sha': commit_sha,
                        'repo_name': repo_name,
                        'error': response.json()["message"],
                        'message': str(e)
                    }, f, indent=2)
                return
            logger.error(f"GitHub API request failed for {commit_sha}: {str(e)}")
            return
        except requests.exceptions.RequestException as e:
            logger.error(f"GitHub API request failed for {commit_sha}: {str(e)}")
            return
        except Exception as e:
            logger.error(f"Unexpected error processing {commit_sha}: {str(e)}")
            return


def run_heavy_tail_crawl(input_file, output_dir, max_workers=10):
    global GITHUB_HEADERS
    global GITHUB_API_TOKEN
    GITHUB_API_TOKEN = os.getenv('GITHUB_API_TOKEN')
    if not GITHUB_API_TOKEN:
        raise ValueError("GITHUB_API_TOKEN environment variable is not set")

    GITHUB_HEADERS = {
        'Authorization': f'token {GITHUB_API_TOKEN}',
        'Accept': 'application/vnd.github.v3+json'
    }
    


    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_file = Path(input_file)
    if not input_file.exists():
        print(f"Input file {input_file} does not exist.")
        return
    
    # Glob for existing commit files
    existing_files = set(f.stem for f in output_dir.glob('*.json'))
    
    logger.info(f"Starting crawl for {input_file} -> {output_dir}")
    tasks = []
    with open(input_file, 'r') as f:
        for line in f:
            try:
                data = orjson.loads(line)
                commit_sha = data.get('sha')
                repo_name = data.get('repo_name')
                if not commit_sha or not repo_name:
                    logger.warning(f"Missing sha or repo_name in line: {line.strip()}")
                    continue
                if commit_sha in existing_files:
                    # logger.info(f"Already have commit {commit_sha}, skipping.")
                    continue
                tasks.append((commit_sha, repo_name))
            except Exception as e:
                logger.warning(f"Failed to parse line: {line.strip()} | Error: {e}")
    logger.info(f"Crawl will process {len(tasks)} commits from {input_file}.")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_and_save_commit, sha, repo, output_dir) for sha, repo in tasks]
        for future in futures:
            future.result()  # Wait for all to finish
    logger.info("Crawl complete.") 