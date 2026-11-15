from pathlib import Path
import subprocess
import tempfile
import shutil
import tarfile
import json


def download_npm_package(package_name, target_base_dir=None):
    """
    Download an npm package and extract it to the target directory.
    
    Args:
        package_name: Name of the npm package to download
        target_base_dir: Base directory where packages are stored. If None, uses default.
    
    Returns:
        Path to the package directory, or None if download failed.
    """
    if target_base_dir is None:
        target_base_dir = Path(__file__).resolve().parents[3] / "npm" / "packages"
    else:
        target_base_dir = Path(target_base_dir)
    
    target_base_dir.mkdir(parents=True, exist_ok=True)
    
    package_dir = target_base_dir / package_name
    
    # If package already exists, return it
    if package_dir.exists():
        return package_dir
    
    # Create temporary directory for download
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        try:
            # Use npm pack to download the package tarball
            result = subprocess.run(
                ['npm', 'pack', package_name],
                cwd=temp_path,
                capture_output=True,
                text=True,
                check=True
            )
            
            # Find the tarball file (npm pack outputs the filename)
            tarball_name = result.stdout.strip().split('\n')[-1]
            tarball_path = temp_path / tarball_name
            
            if not tarball_path.exists():
                return None
            
            # Extract the tarball
            with tarfile.open(tarball_path, 'r:gz') as tar:
                tar.extractall(path=temp_path)
            
            # Find the extracted package directory (usually package-name-version)
            extracted_dirs = [d for d in temp_path.iterdir() if d.is_dir() and not d.name.startswith('.')]
            if not extracted_dirs:
                return None
            
            extracted_package = extracted_dirs[0]
            
            # Read package.json to get version
            package_json_path = extracted_package / 'package.json'
            if not package_json_path.exists():
                return None
            
            with open(package_json_path, 'r', encoding='utf-8') as f:
                package_json = json.load(f)
            
            version = package_json.get('version')
            if not version:
                return None
            
            # Create the target directory structure: package_name/version/package/
            version_dir = package_dir / version
            package_target = version_dir / 'package'
            package_target.mkdir(parents=True, exist_ok=True)
            
            # Copy the extracted package contents to the target
            for item in extracted_package.iterdir():
                dest = package_target / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)
            
            return package_dir
            
        except subprocess.CalledProcessError:
            return None
        except Exception:
            return None

