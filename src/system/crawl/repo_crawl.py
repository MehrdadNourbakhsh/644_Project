import subprocess
import os
import time
from pathlib import Path
from typing import Optional, Tuple, List
import pandas as pd

# ────────────────────────────────────────────────────────────────────────────────
# Git helpers (no prompts, no credential UI)
# ────────────────────────────────────────────────────────────────────────────────

GIT_ENV = {
    **os.environ,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "echo",
    "SSH_ASKPASS": "echo",
    "GCM_INTERACTIVE": "Never",
}

# Git tree paths are case-sensitive: only Markdown at repo root, most common spellings first.
README_CANDIDATES: List[str] = [
    "README.md",
    "readme.md",
]


def _safe_read_text(path: Path) -> str:
    """Read file bytes and decode with basic BOM/encoding heuristics.

    Tries utf-8 first, then utf-16 if BOM present or utf-8 fails, finally falls
    back to latin-1 with replacement to avoid raising UnicodeDecodeError.
    """
    data = path.read_bytes()
    # BOM-based quick checks
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except Exception:
            pass
    if data.startswith(b"\xef\xbb\xbf"):
        # UTF-8 with BOM
        try:
            return data.decode("utf-8-sig")
        except Exception:
            pass

    # Try utf-8 first (common case)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # Try utf-16 as a common alternative
        try:
            return data.decode("utf-16")
        except Exception:
            # Last resort: decode as latin-1 and replace errors so we never throw
            return data.decode("latin-1", errors="replace")


def run_git(args: list, timeout: int = 10) -> Tuple[int, str, str]:
    """Run git command with safe env; return (rc, stdout, stderr)."""
    cmd = ["git", "-c", "credential.helper=", "-c", "credential.interactive=never",
           "-c", "http.cookiefile=", "-c", "http.extraheader=", *args]
    # Print the git command for visibility / debugging
    # try:
    #     # print("Running git command:", " ".join(cmd), f"(timeout={timeout})")
    # except Exception:
    #     # Fallback in case joining fails for some reason
    #     print("Running git command (unable to join args):", cmd, f"(timeout={timeout})")

    proc = subprocess.run(
        ["git", "-c", "credential.helper=", "-c", "credential.interactive=never",
         "-c", "http.cookiefile=", "-c", "http.extraheader=", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=timeout,
        env=GIT_ENV,
    )
    return proc.returncode, proc.stdout, proc.stderr

def git_repo_url(repo_name: str) -> str:
    repo_name = repo_name.strip().strip("/")
    return f"https://github.com/{repo_name}.git"

def git_get_default_branch(repo_name: str, timeout: int = 10) -> Tuple[Optional[str], Optional[str]]:
    """
    Return (default_branch, error). If repo doesn't exist or is private, default_branch is None.
    Uses: git ls-remote --symref <url> HEAD
    """
    url = git_repo_url(repo_name)
    rc, out, err = run_git(["ls-remote", "--symref", url, "HEAD"], timeout=timeout)
    if rc != 0:
        low = (out + "\n" + err).lower()
        if "repository not found" in low or "not found" in low:
            return None, "not_found"
        if "authentication failed" in low or "could not read username" in low:
            return None, "auth_required_or_private"
        return None, (err or out or f"exit_code_{rc}").strip()

    # Expected first line like: "ref: refs/heads/main\tHEAD"
    branch = None
    for line in out.splitlines():
        if line.startswith("ref: ") and "\tHEAD" in line:
            # "ref: refs/heads/main\tHEAD" -> "refs/heads/main" -> "main"
            ref = line.split("\t", 1)[0].replace("ref:", "").strip()
            if ref.startswith("refs/heads/"):
                branch = ref.split("/", 2)[-1]
                break
    if not branch:
        # Fallback: try to see common mains if HEAD symref is absent
        for candidate in ["main", "master"]:
            rc2, _, _ = run_git(["ls-remote", url, f"refs/heads/{candidate}"], timeout=timeout)
            if rc2 == 0:
                branch = candidate
                break
    return branch, None if branch else "no_default_branch_detected"

def git_show_file(repo_name: str, branch: str, path: str, timeout: int = 10) -> Tuple[Optional[str], Optional[str]]:
    """
    Return (file_text, error). Error is None on success.
    Uses: git show <url>:<branch>:<path>
    """
    url = git_repo_url(repo_name)
    rc, out, err = run_git(["show", f"{url}:{branch}:{path}"], timeout=timeout)
    if rc == 0:
        return out, None
    low = (out + "\n" + err).lower()
    if "path" in low and "does not exist" in low:
        return None, "path_not_found"
    if "repository not found" in low or "not found" in low:
        return None, "not_found"
    if "authentication failed" in low or "could not read username" in low:
        return None, "auth_required_or_private"
    return None, (err or out or f"exit_code_{rc}").strip()

def git_repo_exists(repo_name: str, timeout: int = 10) -> Tuple[bool, str]:
    """
    Lightweight existence probe using ls-remote (no clone).
    """
    url = git_repo_url(repo_name)
    rc, out, err = run_git(["ls-remote", "--heads", url], timeout=timeout)
    if rc == 0:
        return True, ""
    low = (out + "\n" + err).lower()
    if "repository not found" in low or "not found" in low:
        return False, "not_found"
    if "authentication failed" in low or "could not read username" in low:
        return False, "auth_required_or_private"
    return False, (err or out or f"exit_code_{rc}").strip()

# ────────────────────────────────────────────────────────────────────────────────
# Your original functions — now using git CLI only
# ────────────────────────────────────────────────────────────────────────────────

cached_404s = None
_404_parquet_loaded = False

_readme_index_cache = None

def _load_readme_index(cache_dir: Path):
    """Load the lightweight index file for README lookups. Returns DataFrame or None."""
    global _readme_index_cache
    
    if _readme_index_cache is not None:
        return _readme_index_cache
    
    index_file = cache_dir / "readmes_index.parquet"
    if not index_file.exists():
        return None
    
    try:
        _readme_index_cache = pd.read_parquet(index_file, engine='pyarrow')
        # Set repo_name as index for O(1) lookup
        _readme_index_cache = _readme_index_cache.set_index('repo_name')
        return _readme_index_cache
    except Exception as e:
        return None

def _lookup_readme_in_parquet(repo_name: str, cache_dir: Path) -> Optional[Tuple[str, int]]:
    """Look up README in parquet file using index for fast lookup. Returns (text, status_code) or None if not found.
    
    Uses a lightweight index file to find the row number, then reads just that row.
    """
    parquet_file = cache_dir / "readmes.parquet"
    
    if not parquet_file.exists():
        return None
    
    # Try using index first (fastest)
    index_df = _load_readme_index(cache_dir)
    if index_df is not None and repo_name in index_df.index:
        try:
            row_num = index_df.loc[repo_name, 'row_number']
            # Read just the specific row using pyarrow
            import pyarrow.parquet as pq
            table = pq.read_table(parquet_file, use_pandas_metadata=True)
            row = table.slice(row_num, 1).to_pandas().iloc[0]
            readme = row['readme'] if pd.notna(row['readme']) else None
            status_code = int(row['status_code'])
            return readme, status_code
        except Exception:
            # If index lookup fails, fall through to predicate pushdown
            pass
    
    # Fallback: use predicate pushdown (slower but works without index)
    try:
        df = pd.read_parquet(
            parquet_file,
            filters=[('repo_name', '==', repo_name)],
            engine='pyarrow'
        )
        
        if len(df) == 0:
            return None
        
        row = df.iloc[0]
        readme = row['readme'] if pd.notna(row['readme']) else None
        status_code = int(row['status_code'])
        return readme, status_code
    except Exception:
        pass
    
    return None

def _lookup_readme_in_filesystem(repo_name: str, cache_dir: Path) -> Optional[Tuple[str, int]]:
    """Fallback: look up README in file system. Returns (text, status_code) or None if not found."""
    cache_file = cache_dir / "2" / f"{repo_name.replace('/', '_')}_README.md"
    
    # Handle case where README.md is a directory (seen in errors)
    if cache_file.exists() and cache_file.is_dir():
        return None
    
    if cache_file.exists() and cache_file.is_file():
        try:
            text = _safe_read_text(cache_file)
            return text, 200
        except Exception as e:
            # If we can't read the file, return None
            return None
    
    return None

def get_readme(repo_name: str, cache_dir: Path, timeout: int = 10, cache_only: bool = False) -> Tuple[str, int]:
    """
    Fetch README.md from the default branch using:
        git clone --filter=blob:none --no-checkout https://github.com/<repo>.git
        cd <repo>
        git sparse-checkout init --cone
        git sparse-checkout set README.md
        git checkout
    Returns (text, status_code) where 200=OK, 404=missing, 401=private, -1=error.
    
    First checks parquet cache, then falls back to file system, then crawls if not found.
    
    Args:
        repo_name: Repository name in format "owner/repo"
        cache_dir: Directory for caching README files
        timeout: Timeout for git operations
        cache_only: If True, skip network cloning and return None if not in cache
    """

    global cached_404s, _404_parquet_loaded
    
    # Load 404s - try parquet first (much faster for large sets), fall back to txt file
    if cached_404s is None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_404s = set()
        
        # Try loading from parquet file first (if it exists)
        parquet_404_file = cache_dir / "cached_404s.parquet"
        if parquet_404_file.exists() and not _404_parquet_loaded:
            try:
                # Load just the repo_name column - very lightweight
                df_404s = pd.read_parquet(parquet_404_file, columns=['repo_name'], engine='pyarrow')
                cached_404s = set(df_404s['repo_name'].tolist())
                _404_parquet_loaded = True
            except Exception as e:
                # If parquet fails, fall back to txt
                pass
        
        # Fall back to txt file if parquet doesn't exist or failed
        if not cached_404s:
            cached_file = cache_dir / "cached_404s.txt"
            if cached_file.exists():
                # For very large files, read in chunks to avoid memory issues
                try:
                    with open(cached_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            line = line.rstrip()
                            if line.strip():
                                cached_404s.add(line)
                except Exception as e:
                    print(f"Warning: Could not read cached_404s.txt: {e}")
    
    # Check cached 404s first (fast lookup)
    if repo_name in cached_404s:
        return None, 404
    
    # Try parquet lookup first (most efficient)
    result = _lookup_readme_in_parquet(repo_name, cache_dir)
    if result is not None:
        return result
    
    # Fall back to file system lookup (backward compatibility)
    result = _lookup_readme_in_filesystem(repo_name, cache_dir)
    if result is not None:
        return result
    
    # If cache_only is True, return None if not in cache
    if cache_only:
        return None, 404
    
    # If not found in cache, crawl it
    print(f"GIT CLONE: {repo_name} (not in parquet or file cache, attempting clone)")

    url = f"https://github.com/{repo_name}.git"
    cache_file = cache_dir / "2" / f"{repo_name.replace('/', '_')}_README.md"

    # Common git flags to ensure we do NOT prompt or use stored credentials.
    git_flags = [
        "-c", "credential.helper=",
        "-c", "credential.interactive=never",
        "-c", "http.cookiefile=",
        "-c", "http.extraheader=",
    ]

    try:
        import tempfile

        # Use the system temporary directory for clone operations so we do not
        # create transient clone directories under the persistent cache_dir.
        # cache_dir is reserved for final readme files and cached_404s only.
        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            tmp_path = Path(tmpdir)
            repo_dir = tmp_path / repo_name.split("/")[-1]

            # 1) git clone --filter=blob:none --no-checkout <url>
            clone_cmd = ["git", *git_flags, "clone", "--filter=blob:none", "--no-checkout", url]

            proc = subprocess.run(
                clone_cmd,
                cwd=tmp_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
                env=GIT_ENV,
            )
            if proc.returncode != 0:
                err = (proc.stderr + proc.stdout).lower()
                if "not found" in err or "repository not found" in err:
                    open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                    cached_404s.add(repo_name)
                    print(f"GIT CLONE 404: {repo_name} (repository not found)")
                    return None, 404
                if "authentication failed" in err or "could not read username" in err or "access denied" in err:
                    open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                    cached_404s.add(repo_name)
                    print(f"GIT CLONE 401: {repo_name} (private or authentication failed)")
                    return None, 401
                print(f"GIT CLONE ERROR: {repo_name} - {err[:200]}")
                return None, -1

            # 2) git sparse-checkout init --cone
            init_cmd = ["git", *git_flags, "-C", str(repo_dir), "sparse-checkout", "init", "--cone"]

            # try:
            #     # print("Running git command:", " ".join(init_cmd))
            # except Exception:
            #     # print("Running git command:", init_cmd)

            proc = subprocess.run(
                init_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
                env=GIT_ENV,
            )
            if proc.returncode != 0:
                err = (proc.stderr + proc.stdout).lower()
                if "authentication failed" in err or "could not read username" in err or "access denied" in err:
                    return None, 401
                print("returning none", err)
                return None, -1

            # 3) git sparse-checkout set README.md
            set_cmd = ["git", *git_flags, "-C", str(repo_dir), "sparse-checkout", "set", "README.md"]

            # try:
            #     print("Running git command:", " ".join(set_cmd))
            # except Exception:
            #     print("Running git command:", set_cmd)

            proc = subprocess.run(
                set_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
                env=GIT_ENV,
            )
            if proc.returncode != 0:
                # If README.md doesn't exist on default branch, this often shows up as a pathspec error.
                err = (proc.stderr + proc.stdout).lower()
                if "pathspec" in err or "did not match any files" in err or "no such file" in err:
                    # README not present on default branch -> treat like 404 and cache
                    open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                    cached_404s.add(repo_name)
                    return None, 404
                # Some empty repositories have no commits; `git checkout` / sparse actions
                # may surface a message like: "fatal: you are on a branch yet to be born".
                # Treat this as a 404 (no README to read) and cache the result.
                if "branch yet to be born" in err or "you are on a branch yet to be born" in err:
                    open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                    cached_404s.add(repo_name)
                    return None, 404
                if "authentication failed" in err or "could not read username" in err or "access denied" in err:
                    open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                    cached_404s.add(repo_name)
                    return None, 401
                print("returning none", err)
                open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                cached_404s.add(repo_name)
                return None, -1

            # 4) git checkout (default branch)
            checkout_cmd = ["git", *git_flags, "-C", str(repo_dir), "checkout"]

            # try:
            #     print("Running git command:", " ".join(checkout_cmd))
            # except Exception:
            #     print("Running git command:", checkout_cmd)

            proc = subprocess.run(
                checkout_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
                env=GIT_ENV,
            )
            if proc.returncode != 0:
                err = (proc.stderr + proc.stdout).lower()
                if "authentication failed" in err or "could not read username" in err or "access denied" in err:
                    return None, 401
                # If checkout failed due to README missing, treat as 404; otherwise generic error.
                if "pathspec" in err or "did not match any file" in err or "no such file" in err:
                    open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                    cached_404s.add(repo_name)
                    return None, 404
                # Special-case: empty repo / no commits triggers a Git message like
                # "fatal: you are on a branch yet to be born". Treat it as 404 and cache.
                # if "branch yet to be born" in err or "you are on a branch yet to be born" in err:
                open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                cached_404s.add(repo_name)
                return None, 404
                print("returning none", err)
                return None, -1

            # Read README.md from the working tree
            readme_path = repo_dir / "README.md"
            if not readme_path.exists():
                open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                cached_404s.add(repo_name)
                return None, 404
            
            # Handle case where README.md is a directory (seen in errors)
            if readme_path.is_dir():
                open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
                cached_404s.add(repo_name)
                return None, 404

            text = _safe_read_text(readme_path)
            # Ensure cache file parent directory exists
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(text)
            print(f"GIT CLONE SUCCESS: {repo_name} (cached to {cache_file})")
            return text, 200

    except subprocess.TimeoutExpired:
        open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
        cached_404s.add(repo_name)
        print(f"GIT CLONE TIMEOUT: {repo_name} (exceeded {timeout}s timeout)")
        return None, 404
    except Exception as e:
        open(cache_dir / "cached_404s.txt", "a").write(repo_name + "\n")
        cached_404s.add(repo_name)
        # Last-resort catch to retain original semantics.
        print(f"GIT CLONE EXCEPTION: {repo_name} - {type(e).__name__}: {e}")
        return None, -1

def probe_repo_helper(repo_data):
    """
    Helper function for probing a single repository using git CLI.
    Returns (repo, synthetic_http_status, prob)
      - 200: accessible public repo
      - 404: not found
      - 401: private/auth required
      - -1 : unknown/other error
    """
    repo, prob, cached = repo_data
    if repo in cached:
        return (repo, cached[repo], prob)

    print(f"    Probing repository (git): {repo} (prob: {prob:.3f})")
    exists, err = git_repo_exists(repo, timeout=8)
    if exists:
        status = 200
    else:
        if err == "not_found":
            status = 404
        elif err == "auth_required_or_private":
            status = 401
        else:
            print(f"      git probe error for {repo}: {err}")
            status = -1
    return (repo, status, prob)

def probe_repo_helper_name(repo_name: str):
    """
    Single-arg variant: (repo_name, synthetic_http_status)
    """
    try:
        exists, err = git_repo_exists(repo_name, timeout=8)
        if exists:
            return (repo_name, 200)
        if err == "not_found":
            return (repo_name, 404)
        if err == "auth_required_or_private":
            return (repo_name, 401)
        return (repo_name, -1)
    except Exception as e:
        print(f"      Error probing {repo_name}: {e}")
        return (repo_name, -1)
