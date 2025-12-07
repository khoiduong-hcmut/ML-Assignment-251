import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
FEATURES_DIR = os.path.join(BASE_DIR, 'features')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Create directories if not exist
for d in [DATA_DIR, FEATURES_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Data Config
IMDB_BASE_URL = 'https://datasets.imdbws.com/'
FILES_TO_DOWNLOAD = ['title.basics.tsv.gz', 'title.ratings.tsv.gz', 'title.principals.tsv.gz', 'title.crew.tsv.gz']

# Random State
RANDOM_STATE = 42