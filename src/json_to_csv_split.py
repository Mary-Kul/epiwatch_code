import json
import pandas as pd

def main():
    json_path = "/workspace/data/computage_bench/balanced_train_test_split.json"
    csv_path = "/workspace/data/computage_bench/balanced_train_test_split.csv"
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Create a list of dictionaries for each sample
    rows = []
    
    # Add train samples
    for sample_id in data['splits']['train']:
        row = {'SampleID': sample_id, 'Split': 'train'}
        # Add metadata if available
        if sample_id in data['sample_metadata']:
            row.update(data['sample_metadata'][sample_id])
        rows.append(row)
        
    # Add test samples
    for sample_id in data['splits']['test']:
        row = {'SampleID': sample_id, 'Split': 'test'}
        # Add metadata if available
        if sample_id in data['sample_metadata']:
            row.update(data['sample_metadata'][sample_id])
        rows.append(row)
        
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"CSV saved to {csv_path}")
    print(f"Total samples: {len(df)}")
    print(df['Split'].value_counts())

if __name__ == "__main__":
    main()
