import pandas as pd
from clickhouse_driver import Client
import collections
from pathlib import Path
from tqdm import tqdm
import clickhouse_connect
import time

def batch_query(client, query_template, param_name, values, batch_size=250):
    """
    Execute a batched query on ClickHouse.
    
    Args:
        client (clickhouse_driver.Client): ClickHouse client instance.
        query_template (str): SQL query template with a placeholder for the parameter.
        param_name (str): Name of the parameter to be batched.
        values (list): List of values to be batched.
        batch_size (int, optional): Number of values to query at once.
    
    Returns:
        list: Combined results from all batches.
    """
    print("WARNING: using deprecated (slow) batch query")
    all_results = []
    if type(values) == set:
        values = list(values)
        for i in tqdm(range(0, len(values), batch_size), desc="Batch querying"):
            batch = values[i:i+batch_size]
            query = query_template % {param_name: batch}
            params = {param_name: batch}
            # print(query, params)
            results = client.execute(query, params)
            all_results.extend(results)
    return all_results