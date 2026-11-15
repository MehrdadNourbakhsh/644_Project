import orjson
import time
from collections import deque
from .utils import logger

def process_batch(batch_files):
    batch_start_time = time.time()
    batch_records = []
    for json_file in batch_files:
        try:
            with open(json_file, 'r') as f:
                try:
                    data = orjson.loads(f.read())
                except orjson.JSONDecodeError as e:
                    logger.error(f"[process_batch] Error decoding JSON from {json_file}: {e}")
                    continue
            # https://api.github.com/repos/kazmyriad/counter-app/commits/fecc3a48ec035c355b5c0e0c671f898b11b7e2f2
            record = {
                'sha': data.get('sha'),
                'files': orjson.dumps(data.get("files")).decode('utf-8'),  # Convert to string
                'error': data.get("error"),
                'commit_datetime': data.get("commit", {}).get("committer", {}).get("date")
            }
            batch_records.append(record)
        except FileNotFoundError:
            logger.error(f"[process_batch] File not found: {json_file}")
            continue
        except Exception as e:
            logger.error(f"[process_batch] Error loading {json_file}: {e}")
            continue
    batch_time = time.time() - batch_start_time
    return batch_records, batch_time
