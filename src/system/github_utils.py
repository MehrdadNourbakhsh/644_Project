import pandas as pd
from clickhouse_driver import Client
import yaml
import collections
from pathlib import Path
from tqdm import tqdm
from clickhouse_utils import batch_query
import clickhouse_connect
import time

def get_github_repos_by_day(start_date, end_date, client, num_rows=None):
    """
    Query ClickHouse for GitHub repositories by day.

    Args:
        start_date (str): Start date for the query (YYYY-MM-DD).
        end_date (str): End date for the query (YYYY-MM-DD).
        num_rows (int, optional): Limit for the number of rows returned.

    Returns:
        pandas.DataFrame: DataFrame containing the repo_name results.
    """
    year = start_date.split("-")[0]
    year_str = "github_events" + (("_" + year) if year != "2023" else "")

    if num_rows is not None:
        print(f"Limiting results to {num_rows} rows")
        query = """
        SELECT DISTINCT repo_name
        FROM %(year_str)s
        WHERE created_at IS NOT NULL
          AND created_at >= %(start_date)s
          AND created_at < %(end_date)s
        ORDER BY repo_name
        LIMIT %(num_rows)s
        """
        params = {
            "start_date": start_date,
            "end_date": end_date,
            "num_rows": num_rows,
            "year_str": year_str,
        }
    else:
        print("No row limit specified, returning all results")
        query = """
        SELECT DISTINCT repo_name
        FROM %(year_str)s
        WHERE created_at IS NOT NULL
          AND created_at >= %(start_date)s
          AND created_at < %(end_date)s
        ORDER BY repo_name
        """
        params = {
            "start_date": start_date,
            "end_date": end_date,
            "year_str": year_str,
        }

    results = client.execute(query, params)
    return pd.DataFrame(results, columns=["repo_name"]).drop_duplicates()

def get_github_events_by_actor(actor_logins, event_data, client=None, batch_size=1000):
    """
    Query ClickHouse for GitHub events given a set of actor_logins, using temporary table join.
    
    Args:
        actor_logins (list): List of actor_login strings.
        client (clickhouse_connect.Client, optional): ClickHouse client instance. If None, a new client is created.
        batch_size (int, optional): Deprecated, kept for compatibility.
        event_data (str): Which event data to query ("fill", "2015_2020", "2020_apr2025").
    
    Returns:
        pandas.DataFrame: DataFrame containing the query results.
    """
    if client is None:
        client = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    
    # Create a DataFrame with actor_logins
    actor_logins = list(actor_logins)
    temp_df = pd.DataFrame({'actor_login': actor_logins})
    
    # Create a temporary table name
    temp_table = "temp_actor_logins_" + str(hash(str(actor_logins)) % 1000000)

    try:
        # Insert the DataFrame as a temporary table
        client.command(f"""
        CREATE TABLE {temp_table} (
            actor_login String
        ) ENGINE = Memory
        """)


        client.insert_df(temp_table, temp_df)
        
        if event_data == "fill":
            query = f"""
            SELECT DISTINCT e.actor_id, e.actor_login
            FROM github_events_fill e
            INNER JOIN {temp_table} t ON e.actor_login = t.actor_login
            """
        elif event_data == "2015_2020":
            query = f"""
            SELECT DISTINCT actor_id, actor_login 
            FROM (
                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2015 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2016 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2017 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2018 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2019 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2020 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login
            )
            """
        elif event_data == "2020_apr2025":
            query = f"""
            SELECT DISTINCT actor_id, actor_login 
            FROM (
                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2020 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2021 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2022 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2024 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login

                UNION ALL

                SELECT DISTINCT e.actor_id, e.actor_login
                FROM github_events_2025 e
                INNER JOIN {temp_table} t ON e.actor_login = t.actor_login
            )
            """
        
        # Execute the query
        results = client.query_df(query)
    finally:
        try:
            client.command(f"DROP TABLE IF EXISTS {temp_table}")
        except:
            pass  # Ignore errors during cleanup
    
    return results.drop_duplicates()

def get_github_events_by_repo(repo_names, event_data="2020_apr2025", client=None, batch_size=1000, cols=["repo_id", "repo_name"]):
    """
    Query ClickHouse for GitHub events given a set of repo_names, using temporary table join.
    
    Args:
        repo_names (list): List of repo_name strings.
        client (clickhouse_connect.Client, optional): ClickHouse client instance. If None, a new client is created.
        batch_size (int, optional): Deprecated, kept for compatibility.
        event_data (str): Which event data to query ("fill", "2015_2020", "2020_apr2025").
    
    Returns:
        pandas.DataFrame: DataFrame containing the query results.
    """
    if client is None:
        client = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    
    # Create a DataFrame with repo_names
    temp_df = pd.DataFrame({'repo_name': repo_names})
    
    # Create a temporary table name
    temp_table = "temp_repo_names_" + str(hash(str(repo_names)) % 1000000)
    
    try:
        # Insert the DataFrame as a temporary table
        client.command(f"""
        CREATE TABLE {temp_table} (
            repo_name String
        ) ENGINE = Memory
        """)

        client.insert_df(temp_table, temp_df)
        cols_str_e = ", ".join([("e." + x) for x in cols]) if cols else "*"
        cols_str = ", ".join(cols) if cols else "*"
        if event_data == "fill":
            query = f"""
            SELECT DISTINCT {cols_str_e}
            FROM github_events_fill e
            INNER JOIN {temp_table} t ON e.repo_name = t.repo_name
            """
        elif event_data == "2015_2020":
            query = f"""
            SELECT DISTINCT {cols_str}
            FROM (
                SELECT DISTINCT {cols_str_e}
                FROM github_events_2015 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2016 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2017 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2018 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2019 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2020 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name
            )
            """
        elif event_data == "2020_apr2025":
            query = f"""
            SELECT DISTINCT {cols_str}
            FROM (
                SELECT DISTINCT {cols_str_e}
                FROM github_events_2020 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2021 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2022 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2024 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name

                UNION ALL

                SELECT DISTINCT {cols_str_e}
                FROM github_events_2025 e
                INNER JOIN {temp_table} t ON e.repo_name = t.repo_name
            )
            """
        
        # Execute the query
        results = client.query_df(query)
        
    finally:
        # Clean up temporary table
        try:
            client.command(f"DROP TABLE IF EXISTS {temp_table}")
        except:
            pass  # Ignore errors during cleanup
    
    return results.drop_duplicates()

def read_report_file(report_path):
    """
    Read a report file and extract actor_logins and repo_names.
    
    Args:
        report_path (str): Path to the report file.
    
    Returns:
        dict: Dictionary with sets of data found in the report.
              For text files: keys like "repo_name", "actor_login", etc.
              For JSON files: "repo_name" and "tags" keys.
    """
    import os
    import json

    data = {
        "repo_name": set(),
        "actor_login": set(),
        "package_name": set(),
    }

    try:
        with open(report_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                if ':' in line:
                    key, value = line.split(':', 1)
                    data[key].add(value)

        print(f"Found in {report_path}:")
        for key in data.keys():
            print(f"{key}: {len(data[key])}")
    
    except FileNotFoundError:
        print(f"Warning: Report file {report_path} not found")
    except Exception as e:
        print(f"Error reading report file {report_path}: {str(e)}")
    
    return data

def get_features_from_ids(actor_ids, repo_ids, event_data, client=None):
    """
    Get features directly from actor_ids and repo_ids.
    
    Args:
        actor_ids (list): List of actor IDs to fetch features for
        repo_ids (list): List of repo IDs to fetch features for
        event_data (str): Which event data to query ("fill", "2015_2020", "2020_apr2025")
        client (clickhouse_connect.Client, optional): ClickHouse client instance
    
    Returns:
        tuple: (actor_features_df, repo_features_df) DataFrames containing the feature rows
    """
    if client is None:
        client = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    
    actor_features_df = pd.DataFrame()
    repo_features_df = pd.DataFrame()

    # Determine table names based on event_data
    if event_data == "fill":
        actor_table = "actor_features_fill"
        repo_table = "repo_features_fill"
    elif event_data == "2015_2020":
        actor_table = "actor_features_2015_2020"
        repo_table = "repo_features_2015_2020"
    elif event_data == "2020_apr2025":
        actor_table = "actor_features"
        repo_table = "repo_features"

    # Fetch actor features using temporary table approach
    if actor_ids:
        actor_ids = list(actor_ids)
        temp_df = pd.DataFrame({'actor_id': actor_ids})
        temp_table = "temp_actor_ids_" + str(hash(str(actor_ids)) % 1000000)
        
        try:
            # Create temporary table
            client.command(f"""
            CREATE TABLE {temp_table} (
                actor_id Int64
            ) ENGINE = Memory
            """)
            
            client.insert_df(temp_table, temp_df)
            
            query = f"""
            SELECT a.*
            FROM {actor_table} a
            INNER JOIN {temp_table} t ON a.actor_id = t.actor_id
            """
            
            actor_features_df = client.query_df(query)
            print(f"Found {len(actor_features_df)} actor features")
            
        except Exception as e:
            print(f"Error fetching actor features: {str(e)}")
        finally:
            try:
                client.command(f"DROP TABLE IF EXISTS {temp_table}")
            except:
                pass
    
    # Fetch repo features using temporary table approach
    if repo_ids:
        repo_ids = list(repo_ids)
        temp_df = pd.DataFrame({'repo_id': repo_ids})
        temp_table = "temp_repo_ids_" + str(hash(str(repo_ids)) % 1000000)
        
        try:
            # Create temporary table
            client.command(f"""
            CREATE TABLE {temp_table} (
                repo_id Int64
            ) ENGINE = Memory
            """)
            
            client.insert_df(temp_table, temp_df)
            
            query = f"""
            SELECT r.*
            FROM {repo_table} r
            INNER JOIN {temp_table} t ON r.repo_id = t.repo_id
            """
            
            repo_features_df = client.query_df(query)
            print(f"Found {len(repo_features_df)} repo features")
            
        except Exception as e:
            print(f"Error fetching repo features: {str(e)}")
        finally:
            try:
                client.command(f"DROP TABLE IF EXISTS {temp_table}")
            except:
                pass
    
    return actor_features_df.drop_duplicates(), repo_features_df.drop_duplicates()

def get_features_from_ti_sources(config_path=None, client=None, actor_ids=None, repo_ids=None, report_id=None, report=None, use_fill_tables=False, output_dir=None):
    """
    Get features either from TI sources in config.yml or directly from IDs.
    First checks if parquet files exist and loads from them if available.
    
    Args:
        config_path (str, optional): Path to the config.yml file
        client (clickhouse_driver.Client, optional): ClickHouse client instance
        actor_ids (list, optional): List of actor IDs to fetch features for
        repo_ids (list, optional): List of repo IDs to fetch features for
        report_id (str, optional): Report ID to use for organizing ground truth data
        report (dict, optional): Single report to process instead of using config file
        use_fill_tables (bool, optional): Whether to use fill tables instead of regular tables
        output_dir (str or Path, optional): Directory where parquet files should be stored/read from
    
    Returns:
        tuple: (actor_features_df, repo_features_df) DataFrames containing the feature rows
    """
    # Check for existing parquet files
    if output_dir is not None:
        output_dir = Path(output_dir)
        actor_features_path = output_dir / 'actor_features.parquet'
        repo_features_path = output_dir / 'repo_features.parquet'
    else:
        actor_features_path = Path('actor_features.parquet')
        repo_features_path = Path('repo_features.parquet')
    
    if actor_features_path.exists() and repo_features_path.exists():
        print("Found existing parquet files, loading from disk...")
        print(actor_features_path)
        print(repo_features_path)
        actor_features_df = pd.read_parquet(actor_features_path)
        repo_features_df = pd.read_parquet(repo_features_path)
        print(f"Loaded {len(actor_features_df)} actor features and {len(repo_features_df)} repo features from parquet files")
        return actor_features_df, repo_features_df

    if actor_ids is not None or repo_ids is not None:
        return get_features_from_ids(actor_ids or [], repo_ids or [], client, use_fill_tables)
        
    if report is None and config_path is None:
        raise ValueError("Either config_path, report, or actor_ids/repo_ids must be provided")
        
    if client is None:
        client = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    
    actor_ids = []
    repo_ids = []
    actor_id_to_login = {}  # Map to store actor_id -> actor_login
    repo_id_to_name = {}    # Map to store repo_id -> repo_name
    
    if report is not None:
        # Process single report
        print(f"\nProcessing report: {report.get('name', 'Unknown')}")
        if 'report_path' in report:
            report_data = read_report_file(report['report_path'])
            
            # Process actor_logins from report
            if "actor_login" in report_data:
                print(f"Found {len(report_data['actor_login'])} actor_logins in report")
                actor_events = get_github_events_by_actor(report_data['actor_login'], client, use_fill_tables=use_fill_tables)
                if not actor_events.empty:
                    print(f"Found {len(actor_events)} matching actor events")
                    for _, row in actor_events.iterrows():
                        actor_ids.append(row['actor_id'])
                        actor_id_to_login[row['actor_id']] = row['actor_login']
                else:
                    print("No matching actor events found")
            
            # Process repo_names from report
            if "repo_name" in report_data:
                print(f"Found {len(report_data['repo_name'])} repo_names in report")
                repo_events = get_github_events_by_repo(report_data['repo_name'], client, use_fill_tables=use_fill_tables)
                if not repo_events.empty:
                    print(f"Found {len(repo_events)} matching repo events")
                    for _, row in repo_events.iterrows():
                        repo_ids.append(row['repo_id'])
                        repo_id_to_name[row['repo_id']] = row['repo_name']
                else:
                    print("No matching repo events found")
    else:
        # Process all reports from config
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        print(f"Processing {len(config.get('datasets', []))} datasets from config...")
        
        for ds in config.get('datasets', []):
            print(f"\nProcessing dataset: {ds.get('name', 'Unknown')}")
            
            # Read actor_logins and repo_names from report file if available
            if 'report_path' in ds:
                report_data = read_report_file(ds['report_path'])
                
                # Process actor_logins from report
                if "actor_login" in report_data:
                    print(f"Found {len(report_data['actor_login'])} actor_logins in report")
                    actor_events = get_github_events_by_actor(report_data['actor_login'], client, use_fill_tables=use_fill_tables)
                    if not actor_events.empty:
                        print(f"Found {len(actor_events)} matching actor events")
                        for _, row in actor_events.iterrows():
                            actor_ids.append(row['actor_id'])
                            actor_id_to_login[row['actor_id']] = row['actor_login']
                    else:
                        print("No matching actor events found")
                
                # Process repo_names from report
                if "repo_name" in report_data:
                    print(f"Found {len(report_data['repo_name'])} repo_names in report")
                    repo_events = get_github_events_by_repo(report_data['repo_name'], client, use_fill_tables=use_fill_tables)
                    if not repo_events.empty:
                        print(f"Found {len(repo_events)} matching repo events")
                        for _, row in repo_events.iterrows():
                            repo_ids.append(row['repo_id'])
                            repo_id_to_name[row['repo_id']] = row['repo_name']
                    else:
                        print("No matching repo events found")

    # Remove duplicates while preserving order
    actor_ids = list(dict.fromkeys(actor_ids))
    repo_ids = list(dict.fromkeys(repo_ids))
    
    print(f"\nFound {len(actor_ids)} unique actor_ids and {len(repo_ids)} unique repo_ids")
    
    # Get features from IDs and save to parquet files
    actor_features_df, repo_features_df = get_features_from_ids(actor_ids, repo_ids, client, use_fill_tables)
    
    # Save to parquet files for future use
    if not actor_features_df.empty:
        actor_features_df.to_parquet(actor_features_path)
        print(f"Saved {len(actor_features_df)} actor features to {actor_features_path}")
    if not repo_features_df.empty:
        repo_features_df.to_parquet(repo_features_path)
        print(f"Saved {len(repo_features_df)} repo features to {repo_features_path}")
    
    return actor_features_df, repo_features_df

def get_actor_repo_mappings(repo_ids, client=None, batch_size=750, eval_param=False):
    """
    Get actor-repo mappings for a list of repo IDs using batched queries.
    
    Args:
        repo_ids (list): List of repo IDs to get mappings for
        client (clickhouse_driver.Client, optional): ClickHouse client instance
        batch_size (int, optional): Number of repo IDs to query at once
        eval (str or bool, optional): Evaluation mode. If "sourcefinder", queries 2015-2020 tables.
                                     If False (default), queries 2015-2025 tables.
    
    Returns:
        pandas.DataFrame: DataFrame containing actor_id, repo_id, actor_login, and repo_name
    """
    if client is None:
        client = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    
    if eval_param == "sourcefinder":
        print("DOING SOURCEFINDER QUERy")
        # Query only 2015-2020 for sourcefinder evaluation
        query_template = """
        SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
        FROM (
            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2015 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2016 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2017 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2018 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2019 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2020 
            WHERE repo_id IN %(repo_ids)s
        )
        """
    else:
        # Query 2015-2025 for regular usage
        query_template = """
        SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
        FROM (
            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2015 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2016 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2017 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2018 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2019 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2020 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2021 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2022 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2024 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events_2025 
            WHERE repo_id IN %(repo_ids)s

            UNION ALL

            SELECT DISTINCT actor_id, repo_id, actor_login, repo_name
            FROM github_events 
            WHERE repo_id IN %(repo_ids)s
        )
        """
    
    results = batch_query(client, query_template, 'repo_ids', repo_ids, batch_size)
    return pd.DataFrame(results, columns=['actor_id', 'repo_id', 'actor_login', 'repo_name'])

def get_actor_ids_from_logins(actor_logins, client=None, batch_size=1000):
    """
    Get actor IDs for a list of actor logins using batched queries.
    
    Args:
        actor_logins (list): List of actor logins to get IDs for
        client (clickhouse_driver.Client, optional): ClickHouse client instance
        batch_size (int, optional): Number of actor logins to query at once
    
    Returns:
        pandas.DataFrame: DataFrame containing actor_id and actor_login
    """
    if client is None:
        client = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    
    query_template = """
    SELECT DISTINCT actor_id, actor_login
    FROM (
        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2015
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2016
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2017
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2018
        WHERE actor_login IN %(actor_logins)s
        
        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2019
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2020
        WHERE actor_login IN %(actor_logins)s

    )
    """
    results = batch_query(client, query_template, 'actor_logins', actor_logins, batch_size)
    return pd.DataFrame(results, columns=['actor_id', 'actor_login']) 