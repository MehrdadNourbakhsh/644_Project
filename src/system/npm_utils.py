import pandas as pd
from clickhouse_driver import Client
import yaml
import collections
from pathlib import Path
from tqdm import tqdm
from clickhouse_utils import batch_query
import clickhouse_connect
import time

def get_npm_events(packages, client=None, batch_size=1000):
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
    package_names = list(packages)
    temp_df = pd.DataFrame({'package_name': package_names})
    
    # Create a temporary table name
    temp_table = "temp_package_names_" + str(hash(str(package_names)) % 1000000)

    try:
        # Insert the DataFrame as a temporary table
        client.command(f"""
        CREATE TABLE {temp_table} (
            package_name String
        ) ENGINE = Memory
        """)


        client.insert_df(temp_table, temp_df)
        
        query = f"""
        SELECT * 
        FROM (
            SELECT *
            FROM npm_samples e
            INNER JOIN {temp_table} t ON e.package_name = t.package_name
        )
        """
        
        # Execute the query
        results = client.query_df(query)
    finally:
        try:
            client.command(f"DROP TABLE IF EXISTS {temp_table}")
        except:
            pass  # Ignore errors during cleanup
    
    return results.drop_duplicates(subset=["package_name"]).drop(columns=["t.package_name"])

def get_npm_packages_by_day(start_date, end_date, client, num_rows=None):
    """
    Query ClickHouse for npm packages by day.

    Args:
        start_date (str): Start date for the query (YYYY-MM-DD).
        end_date (str): End date for the query (YYYY-MM-DD).
        client (clickhouse_driver.Client): ClickHouse client instance.
        num_rows (int, optional): Limit for the number of rows returned.

    Returns:
        pandas.DataFrame: DataFrame containing the package_name results.
    """
    if num_rows is not None:
        print(f"Limiting results to {num_rows} rows")
        query = """
        SELECT DISTINCT package_name
        FROM npm_samples
        WHERE creation_date IS NOT NULL
          AND creation_date >= %(start_date)s
          AND creation_date < %(end_date)s
        ORDER BY package_name
        LIMIT %(num_rows)s
        """
        params = {
            "start_date": start_date,
            "end_date": end_date,
            "num_rows": num_rows,
        }
    else:
        print("No row limit specified, returning all results")
        query = """
        SELECT DISTINCT package_name
        FROM npm_samples
        WHERE creation_date IS NOT NULL
          AND creation_date >= %(start_date)s
          AND creation_date < %(end_date)s
        ORDER BY package_name
        """
        params = {
            "start_date": start_date,
            "end_date": end_date,
        }

    results = client.execute(query, params)
    return pd.DataFrame(results, columns=["package_name"]).drop_duplicates()
