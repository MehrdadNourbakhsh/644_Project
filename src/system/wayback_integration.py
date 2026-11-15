import requests
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Set
from github_utils import read_report_file
import yaml
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from threading import Thread, Event, Lock

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('wayback_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class WaybackMachineAPI:
    def __init__(self):
        self.base_url = "http://archive.org/wayback/available"
        self.stop_event = Event()
        self.worker_threads = []
        self.write_lock = Lock()
        logger.info("Initialized WaybackMachineAPI")

    def check_url(self, url: str) -> Dict:
        """Check if a URL exists in the Wayback Machine."""
        while True:
            try:
                response = requests.get(self.base_url, params={'url': url})
                if response.status_code == 429:
                    logger.warning(f"Rate limited (429) for URL {url}, sleeping for 60 seconds...")
                    time.sleep(60)
                    continue
                response.raise_for_status()
                data = response.json()
                return {
                    'url': url,
                    'exists': bool(data.get('archived_snapshots', {}).get('closest', {}).get('available', False)),
                    'snapshot_url': data.get('archived_snapshots', {}).get('closest', {}).get('url', None),
                    'timestamp': data.get('archived_snapshots', {}).get('closest', {}).get('timestamp', None),
                    'status': data.get('archived_snapshots', {}).get('closest', {}).get('status', None)
                }
            except Exception as e:
                logger.error(f"Error checking URL {url}: {e}")
                return {
                    'url': url,
                    'exists': False,
                    'error': str(e)
                }

    def get_processed_urls(self, output_file: Path) -> Set[str]:
        """Get set of already processed URLs from the output file."""
        processed_urls = set()
        if output_file.exists():
            try:
                with open(output_file, 'r') as f:
                    for line in f:
                        if line.strip():  # Skip empty lines
                            result = json.loads(line)
                            processed_urls.add(result['url'])
                logger.info(f"Loaded {len(processed_urls)} processed URLs from {output_file}")
            except json.JSONDecodeError as e:
                logger.error(f"Error reading existing results file: {e}")
        return processed_urls

    def worker(self, url_queue: Queue, output_file: Path):
        """Worker thread that processes URLs from the queue."""
        while not self.stop_event.is_set():
            try:
                url = url_queue.get(timeout=1)
                result = self.check_url(url)
                
                # Write result with lock to prevent concurrent writes
                with self.write_lock:
                    with open(output_file, 'a') as f:
                        f.write(json.dumps(result) + '\n')
                        f.flush()
                
                logger.info(f"Processed {url}: {result['exists']}")
                url_queue.task_done()
                
            except Empty:
                continue
            except Exception as e:
                logger.error(f"Error in worker thread: {e}")
                continue

    def start_workers(self, url_queue: Queue, output_file: Path, num_workers: int = 4):
        """Start the worker threads."""
        # Reset stop event for new processing
        self.stop_event.clear()
        self.worker_threads = []
        for i in range(num_workers):
            worker = Thread(target=self.worker, args=(url_queue, output_file), name=f"WaybackWorker-{i}")
            worker.daemon = True
            worker.start()
            self.worker_threads.append(worker)
            logger.info(f"Started worker thread {worker.name}")

    def stop_workers(self):
        """Stop all worker threads."""
        self.stop_event.set()
        for worker in self.worker_threads:
            worker.join()
        logger.info("Stopped all worker threads")

    def process_ground_truth(self, ground_truth_dir: Path, output_dir: Path) -> None:
        """
        Process ground truth data and check URLs against Wayback Machine.
        
        Args:
            ground_truth_dir (Path): Directory containing ground truth data for a specific report
            output_dir (Path): Directory to store Wayback Machine results
        """
        logger.info(f"Starting ground truth processing for directory: {ground_truth_dir}")
        self.output_file = output_dir / 'wayback_results.jsonl'
        logger.info(f"Output file: {self.output_file}")

        # Get set of already processed URLs
        processed_urls = self.get_processed_urls(self.output_file)

        # Read report data
        config_path = Path(__file__).parent / 'config.yml'
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            report_path = config['datasets'][0]['report_path']
            report_data = read_report_file(report_path)
            
            if report_data and 'repo_name' in report_data:
                # Create URL queue
                url_queue = Queue()
                
                # Start worker threads
                self.start_workers(url_queue, self.output_file, 4)
                
                # Add URLs to queue
                for repo_name in report_data['repo_name']:
                    url = f"https://github.com/{repo_name}"
                    
                    # Skip if already analyzed
                    if url in processed_urls:
                        logger.info(f"Skipping {repo_name} - already analyzed")
                        continue
                    
                    url_queue.put(url)
                
                # Wait for queue to be empty
                url_queue.join()
                
                # Stop workers
                self.stop_workers()
                
            else:
                logger.warning("No repository names found in report data")
        except Exception as e:
            logger.error(f"Error in process_ground_truth: {e}")
            self.stop_workers()
            return 

    def process_repos_from_file(self, report_path: str, output_file: Path, num_workers: int = 4) -> None:
        """
        Process repository names from a report file and check their GitHub URLs against Wayback Machine.
        
        Args:
            report_path (str): Path to the report file (e.g., 99.txt)
            output_file (Path): Path to JSONL output file (also used as checkpoint)
            num_workers (int): Number of worker threads to use
        """
        logger.info(f"Starting wayback processing for report file: {report_path}")
        logger.info(f"Output file: {output_file}")
        
        # Ensure output directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Get set of already processed URLs from checkpoint
        processed_urls = self.get_processed_urls(output_file)
        logger.info(f"Found {len(processed_urls)} already processed URLs in checkpoint")
        
        # Read repo names from report file
        report_data = read_report_file(report_path)
        
        if not report_data or 'repo_name' not in report_data:
            logger.warning(f"No repository names found in {report_path}")
            return
        
        repo_names = list(report_data['repo_name'])
        logger.info(f"Found {len(repo_names)} repository names to process")
        
        # Create URL queue
        url_queue = Queue()
        
        # Start worker threads
        self.start_workers(url_queue, output_file, num_workers)
        
        # Add URLs to queue (skip already processed ones)
        added_count = 0
        skipped_count = 0
        for repo_name in repo_names:
            url = f"https://github.com/{repo_name}"
            
            # Skip if already analyzed
            if url in processed_urls:
                skipped_count += 1
                continue
            
            url_queue.put(url)
            added_count += 1
        
        logger.info(f"Added {added_count} URLs to queue, skipped {skipped_count} already processed")
        
        # Wait for queue to be empty
        url_queue.join()
        
        # Stop workers
        self.stop_workers()
        
        logger.info(f"Completed wayback processing. Results saved to {output_file}")

    def process_repos_from_list(self, repo_names: List[str], output_file: Path, num_workers: int = 4) -> None:
        """
        Process a list of repository names and check their GitHub URLs against Wayback Machine.
        
        Args:
            repo_names (List[str]): List of repository names (e.g., ['owner/repo', ...])
            output_file (Path): Path to JSONL output file (also used as checkpoint)
            num_workers (int): Number of worker threads to use
        """
        logger.info(f"Starting wayback processing for {len(repo_names)} repositories")
        logger.info(f"Output file: {output_file}")
        
        # Ensure output directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Get set of already processed URLs from checkpoint
        processed_urls = self.get_processed_urls(output_file)
        logger.info(f"Found {len(processed_urls)} already processed URLs in checkpoint")
        
        # Create URL queue
        url_queue = Queue()
        
        # Start worker threads
        self.start_workers(url_queue, output_file, num_workers)
        
        # Add URLs to queue (skip already processed ones)
        added_count = 0
        skipped_count = 0
        for repo_name in repo_names:
            url = f"https://github.com/{repo_name}"
            
            # Skip if already analyzed
            if url in processed_urls:
                skipped_count += 1
                continue
            
            url_queue.put(url)
            added_count += 1
        
        logger.info(f"Added {added_count} URLs to queue, skipped {skipped_count} already processed")
        
        # Wait for queue to be empty
        url_queue.join()
        
        # Stop workers
        self.stop_workers()
        
        logger.info(f"Completed wayback processing. Results saved to {output_file}")