import wfdb
import os

def download_slpdb():
    record = 'slp01a'
    db = 'slpdb'
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"Downloading {record} from {db} to {data_dir}...")
    try:
        # Download the record and its annotations
        wfdb.dl_database(db, data_dir, records=[record])
        print("Download complete.")
    except Exception as e:
        print(f"Error downloading data: {e}")

if __name__ == "__main__":
    download_slpdb()
