import os
import urllib.request

def download_sample_data():
    """
    Downloads a few sample technical documents to test the RAG system.
    """
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    samples = {
        "python_pep8.txt": "https://raw.githubusercontent.com/python/peps/master/pep-0008.txt",
        "python_pep20.txt": "https://raw.githubusercontent.com/python/peps/master/pep-0020.txt",
    }
    
    print("Downloading sample technical documentation...")
    for filename, url in samples.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            try:
                print(f"Downloading {filename}...")
                urllib.request.urlretrieve(url, filepath)
                print(f"Saved to {filepath}")
            except Exception as e:
                print(f"Failed to download {filename}: {e}")
        else:
            print(f"{filename} already exists.")
            
    print("Sample data ready.")

if __name__ == "__main__":
    download_sample_data()
