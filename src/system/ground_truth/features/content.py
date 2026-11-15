from pathlib import Path
from crawl.repo_crawl import probe_repo_helper, probe_repo_helper_name, get_readme
from multiprocessing import Pool
from functools import partial
import tqdm
import pandas as pd
import json
from .npm import download_npm_package

def get_cached_dataset(config, dataset_id):
    output_dir = Path(config['output_dir'])
    dataset_dir = output_dir / 'datasets' / str(dataset_id)

    if not dataset_dir.exists() or not (dataset_dir / 'features_contents.parquet').exists():
        return None

    return pd.read_parquet(dataset_dir / 'features_contents.parquet')


def write_cached_dataset(df, config, dataset_id):
    output_dir = Path(config['output_dir'])
    dataset_dir = output_dir / 'datasets' / str(dataset_id)
    
    if not dataset_dir.exists():
        dataset_dir.mkdir(parents=True, exist_ok=True)

    df.to_parquet(dataset_dir / 'features_contents.parquet', index=False)
    print(f"Cached dataset {dataset_id} at {dataset_dir / 'features_contents.parquet'}")


def process_package(package_name, npm_entrypoint_only=False):
    """Process a single package and return its content or None."""
    base_path = Path("/data/ubuntu/github_malicious/github-scripts/npm/backstabber/samples/npm")
    packages_path = Path("/data/ubuntu/github_malicious/github-scripts/npm/packages")
    
    package_dir = base_path / package_name
    
    if not package_dir.exists():
        # Check if package exists in packages directory
        package_dir = packages_path / package_name
        if not package_dir.exists():
            # Try to download the package from npm
            downloaded_dir = download_npm_package(package_name, packages_path)
            if downloaded_dir and downloaded_dir.exists():
                package_dir = downloaded_dir
            else:
                return None
    

    full_content = []

    # Find version directories
    version_dirs = [d for d in package_dir.iterdir() if d.is_dir()]
    if not version_dirs:
        return None
    
    # Use the first version directory found
    version_dir = version_dirs[0]
    package_json_path = version_dir / "package" / "package.json"
    package_dir = True
    package_json = None
    if package_json_path.exists():
        try:
            with open(package_json_path, 'r', encoding='utf-8') as f:
                package_json = json.load(f)
                if not npm_entrypoint_only:
                    full_content.append("[PACKAGE.JSON] " + json.dumps(package_json))
        except UnicodeDecodeError:
            # Try to read with fallback encoding
            try:
                with open(package_json_path, 'rb') as f:
                    raw_content = f.read()
                    if b'\x00' not in raw_content[:1024]:
                        decoded_content = raw_content.decode('latin-1')
                        package_json = json.loads(decoded_content)
                        if not npm_entrypoint_only:
                            full_content.append("[PACKAGE.JSON] " + json.dumps(package_json))
            except Exception:
                pass
    else:
        package_json_path = version_dir / "package.json"
        if package_json_path.exists():
            package_dir = False
            try:
                with open(package_json_path, 'r', encoding='utf-8') as f:
                    package_json = json.load(f)
                    if not npm_entrypoint_only:
                        full_content.append("[PACKAGE.JSON] " + json.dumps(package_json))
            except UnicodeDecodeError:
                # Try to read with fallback encoding
                try:
                    with open(package_json_path, 'rb') as f:
                        raw_content = f.read()
                        if b'\x00' not in raw_content[:1024]:
                            decoded_content = raw_content.decode('latin-1')
                            package_json = json.loads(decoded_content)
                            if not npm_entrypoint_only:
                                full_content.append("[PACKAGE.JSON] " + json.dumps(package_json))
                except Exception:
                    pass
    
    # Read package.json
    # with open(package_json_path, 'r', encoding='utf-8') as f:
    #     package_json = json.load(f)
    #     full_content.append("[PACKAGE.JSON] " + json.dumps(package_json))
    
    # Get main file from package.json
    if package_json is not None:
        main_file = package_json.get("main")
        if main_file:
            # Read main file
            if package_dir:
                main_file_path = version_dir / "package" / main_file
            else:
                main_file_path = version_dir / main_file
            if main_file_path.exists() and main_file_path.is_file():
                main_content = None
                try:
                    with open(main_file_path, 'r', encoding='utf-8') as f:
                        main_content = f.read()
                except UnicodeDecodeError:
                    # Check if file is binary by looking for null bytes
                    with open(main_file_path, 'rb') as f:
                        raw_content = f.read()
                        # If file contains null bytes or is mostly non-text, skip it
                        if not b'\x00' in raw_content[:1024] and len(raw_content) != 0:
                            try:
                                main_content = raw_content.decode('latin-1')
                            except Exception:
                                pass
                if main_content is not None:
                    full_content.append("[MAIN CONTENT] " + main_content)
    
    if not npm_entrypoint_only:
        if package_dir:
            readme_path = version_dir / "package" / "README.md"
        else:
            readme_path = version_dir / "README.md"
        readme_content = ""
        if readme_path.exists():
            try:
                with open(readme_path, 'r', encoding='utf-8') as f:
                    readme_content = f.read()
            except UnicodeDecodeError:
                # Try to read README with fallback encoding
                with open(readme_path, 'rb') as f:
                    raw_content = f.read()
                    if b'\x00' in raw_content[:1024]:
                        readme_content = ""
                    else:
                        try:
                            readme_content = raw_content.decode('latin-1')
                        except Exception:
                            readme_content = ""
            if readme_content is not None:
                full_content.append("[README.MD] " + readme_content)
    return " ".join(full_content)


def get_contents(repo_names, config=None, dataset_id=None, identifier_key="repo_name", npm_entrypoint_only=False):
    npm_entrypoint_only = True
    # Ensure repo_names is a list for consistent handling
    if isinstance(repo_names, pd.Series):
        repo_names = repo_names.tolist()
    elif not isinstance(repo_names, list):
        repo_names = list(repo_names)

    if config:
        cached_dataset = get_cached_dataset(config, dataset_id)
        if cached_dataset is not None:
            # Reindex cached dataset to match input repo_names order
            # This ensures deterministic ordering even when loading from cache
            cached_dataset = cached_dataset.set_index(identifier_key)
            cached_dataset = cached_dataset.reindex(repo_names)
            cached_dataset = cached_dataset.reset_index()
            # Validate that all requested repos are in cache (some may be NaN if missing)
            return cached_dataset


    if identifier_key == "package_name":
        num_workers = 32
        print(f"  Using {num_workers} workers for parallel package processing")
        
        contents = []
        with Pool(processes=num_workers) as pool:
            contents = list(tqdm.tqdm(
                pool.imap(partial(process_package, npm_entrypoint_only=npm_entrypoint_only), repo_names),
                total=len(repo_names),
                desc="Processing packages"
            ))

        df = pd.DataFrame(repo_names, columns=[identifier_key])
        df["readme"] = contents

        if config:
            write_cached_dataset(df, config, dataset_id)

        return df


    num_workers = 32
    print(f"  Using {num_workers} workers for parallel crawling")

    crawl_func = partial(get_readme, cache_only=True, cache_dir=Path("./output/content_cache"))
    crawl_results = []
    with Pool(processes=num_workers) as pool:
        crawl_results = list(tqdm.tqdm(
            pool.imap(crawl_func, repo_names), 
            total=len(repo_names),
            desc="Crawling READMEs"
        ))

    df = pd.DataFrame(repo_names, columns=[identifier_key])
    df["readme"] = crawl_results
    df["status_code"] = df["readme"].apply(lambda x: x[1] if x else None)
    df["readme"] = df["readme"].apply(lambda x: x[0] if x else None)

    if config:
        write_cached_dataset(df, config, dataset_id)

    return df
