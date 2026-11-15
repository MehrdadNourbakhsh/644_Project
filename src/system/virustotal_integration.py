import requests
import json
import base64
import time
import logging
from pathlib import Path
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue, Empty
from threading import Thread, Event, Lock
from github_utils import read_report_file
import yaml
from clickhouse_driver import Client
from datetime import datetime
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('virustotal_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VirusTotalAPI:
    def __init__(self, proxy_url: str = "http://crete.astrolavos.gatech.edu"):
        self.proxy_url = proxy_url.rstrip("/")
        self.base_url = f"{self.proxy_url}/api/v3"
        self.headers = {"Accept": "application/json"}
        self.client = Client('localhost', port=29000)
        self.poll_queue = Queue()
        self.stop_event = Event()
        self.worker_threads = []
        logger.info(f"Initialized VirusTotalAPI with proxy URL: {self.proxy_url}")

    def has_recent_analysis(self, report: Dict) -> bool:
        """Check if there's an analysis from 2025 or later."""
        if not report or 'data' not in report or 'attributes' not in report['data']:
            logger.debug("Report missing required data structure")
            return False
        
        attributes = report['data']['attributes']
        if 'last_analysis_date' in attributes:
            analysis_date = datetime.fromtimestamp(attributes['last_analysis_date'])
            is_recent = analysis_date.year >= 2025
            logger.debug(f"Analysis date: {analysis_date}, is recent: {is_recent}")
            return is_recent
        logger.debug("No last_analysis_date found in report")
        return False

    def submit_url(self, url: str) -> str:
        try:
            # First get the existing report
            url_id = base64.urlsafe_b64encode(url.encode()).decode().strip("=")
            response = None
            while response is None:
                try:
                    response = requests.get(
                        f"{self.base_url}/urls/{url_id}",
                        headers=self.headers,
                        timeout=5
                    )
                except requests.RequestException as e:
                    logger.error(f"Error getting report for {url}: {e}")
                    time.sleep(1)
            
            if response.status_code == 200:
                report = response.json()
                if self.has_recent_analysis(report):
                    logger.info(f"Found recent analysis for {url}, skipping submission")
                    return url_id
            
            # If no recent analysis found, submit new analysis
            logger.info(f"Submitting URL for analysis: {url}")
            response = None
            while response is None:
                try:
                    response = requests.post(
                        f"{self.base_url}/urls",
                        headers=self.headers,
                        data={"url": url},
                        timeout=5
                    )
                except requests.RequestException as e:
                    logger.error(f"Error submitting URL {url}: {e}")
                    time.sleep(1)

            logger.info(f"Successfully submitted URL, got ID: {url_id}")
            return url_id
        except requests.RequestException as e:
            logger.error(f"Error submitting URL {url}: {e}")
            return None

    def poll_worker(self, output_file: Path):
        """Worker thread that continuously polls the queue for URLs to check."""
        while not self.stop_event.is_set():
            time.sleep(1.5)
            try:
                url, repo_name, url_id = self.poll_queue.get(timeout=1)
                
                try:
                    # Get the URL report
                    resp = requests.get(f"{self.base_url}/urls/{url_id}", headers=self.headers)
                    if resp.status_code == 200:
                        report = resp.json()
                        
                        # Check if we have a recent analysis from 2025
                        if self.has_recent_analysis(report):
                            # Get the relationships (binaries) for this URL
                            relationships_resp = None
                            while relationships_resp is None:
                                try:
                                    relationships_resp = requests.get(
                                        f"{self.base_url}/urls/{url_id}/communicating_files",
                                        headers=self.headers,
                                        timeout=5
                                    )
                                except requests.RequestException as e:
                                    logger.error(f"Error getting relationships for {repo_name}: {e}")
                                    time.sleep(1)
                            print(f"{self.base_url}/urls/{url_id}/communicating_files")
                            
                            if relationships_resp.status_code == 200:
                                relationships = relationships_resp.json()
                                
                                # Create output directory if it doesn't exist
                                output_dir = output_file.parent / 'binary_relationships'
                                output_dir.mkdir(exist_ok=True)
                                
                                # Save relationships to a file named after the repo
                                relationship_file = output_dir / f"{repo_name.replace('/', '_')}_binaries.json"
                                with open(relationship_file, 'w') as f:
                                    json.dump({
                                        'url': url,
                                        'repo_name': repo_name,
                                        'relationships': relationships
                                    }, f, indent=2)
                                
                                logger.info(f"Successfully saved binary relationships for {repo_name}")
                            else:
                                logger.error(f"Failed to get relationships for {repo_name}: {relationships_resp.status_code}")
                                # self.poll_queue.put((url, repo_name, url_id))
                        else:
                            # Analysis not from 2025, requeue
                            logger.info(f"Analysis not from 2025 for {repo_name}, requeuing")
                            self.poll_queue.put((url, repo_name, url_id))
                    elif resp.status_code != 404:
                        logger.error(f"Error getting report for {repo_name}: {resp.status_code} - {resp.text}")
                    else:
                        self.poll_queue.put((url, repo_name, url_id))
                        
                except requests.RequestException as e:
                    logger.error(f"Request error while polling {repo_name}: {e}")
                    self.poll_queue.put((url, repo_name, url_id))
                
            except Empty:
                continue
            except Exception as e:
                logger.error(f"Unexpected error in poll worker: {e}")
                continue

    def start_workers(self, num_workers: int = 1):
        """Start the worker threads."""
        self.worker_threads = []
        for i in range(num_workers):
            worker = Thread(target=self.poll_worker, args=(self.output_file,), name=f"VTWorker-{i}")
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

    def submit_worker(self, submission_queue: Queue, output_file: Path):
        """Worker thread that continuously processes URLs from the submission queue."""
        while not self.stop_event.is_set():
            # print(1)
            time.sleep(1.5)
            try:
                # print(2)
                repo_name = submission_queue.get(timeout=1)
                # print(3)
                url = f"https://github.com/{repo_name}"
                
                # Submit URL and add to polling queue
                url_id = self.submit_url(url)
                if url_id:
                    self.poll_queue.put((url, repo_name, url_id))
                    logger.info(f"Added {repo_name} to polling queue")
                # print(4)
                # time.sleep(0.1)  # Sleep to avoid rate limiting
                
            except Empty:
                # time.sleep(0.1)  # Sleep when queue is empty
                continue
            except Exception as e:
                logger.error(f"Unexpected error in submit worker: {e}")
                # time.sleep(0.1)  # Sleep on error
                continue
        print("STOPPED")

    def start_submission_workers(self, num_workers: int = 1):
        """Start the URL submission worker threads."""
        self.submission_worker_threads = []
        self.submission_queue = Queue()
        
        for i in range(num_workers):
            worker = Thread(target=self.submit_worker, args=(self.submission_queue, self.output_file,), name=f"VTSubmitWorker-{i}")
            worker.daemon = True
            worker.start()
            self.submission_worker_threads.append(worker)
            logger.info(f"Started submission worker thread {worker.name}")

    def stop_submission_workers(self):
        """Stop all submission worker threads."""
        for worker in self.submission_worker_threads:
            worker.join()
        logger.info("Stopped all submission worker threads")

    def process_ground_truth(self, ground_truth_dir: Path, output_dir: Path) -> None:
        """
        Process ground truth data and run VirusTotal analysis using a queue-based system.
        
        Args:
            ground_truth_dir (Path): Directory containing ground truth data for a specific report
            output_dir (Path): Directory to store VirusTotal results
        """
        logger.info(f"Starting ground truth processing for directory: {ground_truth_dir}")
        self.output_file = output_dir / 'vt_results.json'
        logger.info(f"Output file: {self.output_file}")

        # Load existing results
        existing_results = []
        existing_urls = set()
        if self.output_file.exists():
            try:
                with open(self.output_file, 'r') as f:
                    existing_results = json.load(f)
                existing_urls = {r['url'] for r in existing_results}
                logger.info(f"Loaded {len(existing_results)} existing results")
            except json.JSONDecodeError as e:
                logger.error(f"Error reading existing results file: {e}")

        # Read report data
        config_path = Path(__file__).parent / 'config.yml'
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            report_path = config['datasets'][0]['report_path']
            report_data = read_report_file(report_path)
            
            if report_data and 'repo_name' in report_data:
                # Start worker threads for both submission and polling
                worker_manager = Thread(target=self.start_workers, args=(1,))
                worker_manager.daemon = True
                worker_manager.start()
                
                # Start submission workers
                self.start_submission_workers(1)
                
                # Add repos to submission queue
                for repo_name in report_data['repo_name']:
                    url = f"https://github.com/{repo_name}"
                    
                    # Skip if already analyzed
                    if url in existing_urls:
                        logger.info(f"Skipping {repo_name} - already analyzed")
                        continue
                    
                    self.submission_queue.put(repo_name)
                
                # # Wait for submission queue to be empty
                # while not self.submission_queue.empty():
                #     time.sleep(1)
                
                # # Wait for polling queue to be empty
                # while not self.poll_queue.empty():
                #     time.sleep(1)
                
                # Stop all workers
                self.stop_submission_workers()
                self.stop_workers()
                
            else:
                logger.warning("No repository names found in report data")
        except Exception as e:
            logger.error(f"Error in process_ground_truth: {e}")
            self.stop_submission_workers()
            self.stop_workers()
            return
