import yaml
import pandas as pd

class GroundTruthDataset:
    def __init__(self, id, name, url, notes):
        self.id = id
        self.name = name
        self.url = url
        self.notes = notes

    def __repr__(self):
        return f"<Dataset {self.id}: {self.name}>"

def load_datasets_from_yaml(yaml_path):
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    datasets = []
    for ds in config.get('datasets', []):
        datasets.append(GroundTruthDataset(
            id=ds['id'],
            name=ds['name'],
            url=ds['url'],
            notes=ds.get('notes', '')
        ))
    return datasets

def get_github_events(actor_logins=None, repo_names=None, client=None):
    """
    Query ClickHouse for GitHub events given a set of actor_logins or repo_names.
    
    Args:
        actor_logins (list, optional): List of actor_login strings.
        repo_names (list, optional): List of repo_name strings.
        client (clickhouse_driver.Client, optional): ClickHouse client instance. If None, a new client is created.
    
    Returns:
        pandas.DataFrame: DataFrame containing the query results.
    """
    if client is None:
        from clickhouse_driver import Client
        client = Client('localhost', port=29000)
    
    query = "SELECT * FROM github_events WHERE 1=1"
    params = {}
    
    if actor_logins:
        query += " AND actor_login IN %(actor_logins)s"
        params['actor_logins'] = actor_logins
    
    if repo_names:
        query += " AND repo_name IN %(repo_names)s"
        params['repo_names'] = repo_names
    
    results = client.execute(query, params)
    column_names = [desc[0] for desc in client.execute('DESCRIBE TABLE github_events')]
    df = pd.DataFrame(results, columns=column_names)
    return df 