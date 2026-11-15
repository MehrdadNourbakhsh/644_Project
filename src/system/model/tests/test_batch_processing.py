import pytest
import json
import tempfile
from pathlib import Path
from ..batch_processing import process_batch, process_json_file

@pytest.fixture
def sample_json_file():
    """Create a temporary JSON file with sample data."""
    data = {
        'actor_login': 'test_user',
        'actor_id': 123,
        'sha': 'abc123',
        'repo_name': 'test_repo',
        'repo_id': 456,
        'commit_info': {
            'files': ['file1.py', 'file2.py'],
            'error': None,
            'commit': {
                'committer': {
                    'date': '2024-01-01T00:00:00Z'
                }
            }
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(data, f)
        return Path(f.name)

def test_process_json_file(sample_json_file):
    """Test processing a single JSON file."""
    result = process_json_file(sample_json_file)
    
    assert result is not None
    assert result['actor_login'] == 'test_user'
    assert result['actor_id'] == 123
    assert result['sha'] == 'abc123'
    assert result['repo_name'] == 'test_repo'
    assert result['repo_id'] == 456
    assert result['files'] == ['file1.py', 'file2.py']
    assert result['error'] is None
    assert result['commit_datetime'] == '2024-01-01T00:00:00Z'

def test_process_batch(sample_json_file):
    """Test processing a batch of JSON files."""
    batch_files = [sample_json_file]
    records, batch_time = process_batch(batch_files)
    
    assert len(records) == 1
    assert isinstance(batch_time, float)
    assert batch_time > 0
    
    record = records[0]
    assert record['actor_login'] == 'test_user'
    assert record['actor_id'] == 123
    assert record['sha'] == 'abc123'
    assert record['repo_name'] == 'test_repo'
    assert record['repo_id'] == 456
    assert isinstance(record['files'], str)  # Should be JSON string
    assert record['error'] is None
    assert record['commit_datetime'] == '2024-01-01T00:00:00Z'

def test_process_json_file_invalid():
    """Test processing an invalid JSON file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        f.write('invalid json')
        result = process_json_file(Path(f.name))
        assert result is None 