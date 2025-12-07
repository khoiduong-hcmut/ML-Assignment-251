import os
import gzip
import shutil
import urllib.request
import pandas as pd
import gc
from tqdm.auto import tqdm
from .config import DATA_DIR, IMDB_BASE_URL, FILES_TO_DOWNLOAD

class TqdmUpTo(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None: self.total = tsize
        self.update(b * bsize - self.n)

def download_file(url, output_path):
    with TqdmUpTo(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def extract_gzip(gz_path, output_path):
    with gzip.open(gz_path, 'rb') as f_in, open(output_path, 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)

def download_imdb_data():
    print("--- Checking Data Files ---")
    for f in FILES_TO_DOWNLOAD:
        gz_path = os.path.join(DATA_DIR, f)
        extracted_path = os.path.join(DATA_DIR, f.replace(".gz", ""))
        
        if not os.path.exists(extracted_path):
            print(f"Downloading {f}...")
            download_file(IMDB_BASE_URL + f, gz_path)
            print(f"Extracting {f}...")
            extract_gzip(gz_path, extracted_path)
            os.remove(gz_path)
        else:
            print(f"Found {extracted_path}, skipping.")

def load_sample(file_name, filters=None, drop_cols=None, chunksize=100000):
    path = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(path): return pd.DataFrame()
    
    chunks = []
    reader = pd.read_csv(path, sep='\t', low_memory=False, na_values='\\N', chunksize=chunksize, quoting=3)
    for chunk in reader:
        if filters:
            for col, val in filters.items():
                if col in chunk.columns:
                    if isinstance(val, list): chunk = chunk[chunk[col].isin(val)]
                    else: chunk = chunk[chunk[col] == val]
        if drop_cols: chunk = chunk.drop(columns=drop_cols, errors='ignore')
        chunks.append(chunk)
    
    if not chunks: return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)

def build_raw_dataset():
    print("--- Building Raw Dataset ---")
    # 1. Movies
    movies = load_sample('title.basics.tsv', filters={'titleType': 'movie', 'isAdult': 0}, 
                         drop_cols=['endYear', 'isAdult'], chunksize=1000000)
    movies['startYear'] = pd.to_numeric(movies['startYear'], errors='coerce')
    movies['runtimeMinutes'] = pd.to_numeric(movies['runtimeMinutes'], errors='coerce')

    # 2. Ratings
    ratings = load_sample('title.ratings.tsv', filters={'tconst': movies['tconst'].tolist()}, chunksize=500000)
    movies = movies.merge(ratings, on='tconst', how='inner')

    # 3. Principals
    principals = load_sample('title.principals.tsv', filters={'tconst': movies['tconst'].tolist(), 'category': ['actor', 'actress']}, chunksize=1200000)
    if not principals.empty:
        cast_grp = principals.groupby('tconst')['nconst'].apply(lambda x: list(x)[:3]).reset_index().rename(columns={'nconst': 'casts_nconst'})
        movies = movies.merge(cast_grp, on='tconst', how='left')

    # 4. Crew
    crew = load_sample('title.crew.tsv', filters={'tconst': movies['tconst'].tolist()}, chunksize=1000000)
    if not crew.empty:
        crew['directors_nconst'] = crew['directors'].str.split(',').apply(lambda x: x[:3] if isinstance(x, list) else [])
        movies = movies.merge(crew[['tconst', 'directors_nconst']], on='tconst', how='left')

    del ratings, principals, crew
    gc.collect()

    # Target & Cleanup
    movies['is_successful'] = ((movies['averageRating'] >= 6.5) & (movies['numVotes'] >= 5000)).astype(int)
    movies['primary_genre'] = movies['genres'].fillna('Unknown').apply(lambda x: x.split(',')[0] if isinstance(x, str) else 'Unknown')
    
    print(f"Raw Dataset Shape: {movies.shape}")
    return movies