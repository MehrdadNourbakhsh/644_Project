import pandas as pd
import os
import json
from pathlib import Path
from datetime import date as datetime_date

def run_topk_sha_analysis(date, input_file, output_dir, tail_size, output_jsonl):
    """
    Run the top-k SHA analysis for a given date and tail size, outputting to the specified file.
    The tail is calculated by taking the least active users based on commit counts.
    """
    # Ensure output directory exists
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if not os.path.exists(input_file):
        print(f"Input file {input_file} does not exist.")
        return

    df = pd.read_parquet(input_file)
    print(f"Loaded {len(df)} rows from {input_file} for date {date}.")

    # Convert date column to string if it exists
    if 'date' in df.columns:
        df['date'] = df['date'].astype(str)

    # Calculate commits per user using actor_id for better performance
    commits_per_user = df['actor_id'].value_counts().reset_index()
    commits_per_user.columns = ['actor_id', 'num_commits']
    
    # Merge commit counts back to main dataframe
    df = df.merge(commits_per_user, on='actor_id')
    
    # Sort by commit count and take the tail
    df_sorted = df.sort_values('num_commits', ascending=False)
    tail_df = df_sorted.tail(tail_size)
    
    # Drop duplicates on (actor_id, sha) to ensure unique commits
    tail_df = tail_df.drop_duplicates(subset=['actor_id', 'sha'], keep='first')
    
    # Output the tail rows to output_jsonl
    with open(output_jsonl, 'w') as f:
        for _, row in tail_df.iterrows():
            row_dict = row.to_dict()
            # Convert any remaining date objects to strings
            for key, value in row_dict.items():
                if isinstance(value, datetime_date):
                    row_dict[key] = value.strftime('%Y-%m-%d')
            f.write(json.dumps(row_dict) + '\n')
    print(f"Wrote {len(tail_df)} rows to {output_jsonl} (tail size: {tail_size})")
