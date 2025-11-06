"""
Load movie data for frontend
Called by Node.js backend
"""

import pickle
import json
import sys
import os

try:
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'model.pkl')
    
    # Load saved model data
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    movies_df = model_data['movies_df']
    
    # Convert to list of dictionaries
    movies_list = []
    for idx, row in movies_df.iterrows():
        movies_list.append({
            'title': row['title'],
            'overview': row['overview'],
            'genres': row['genres_text'],
            'poster_path': row.get('poster_path', ''),
            'movie_id': int(row.get('movie_id', idx))
        })
    
    print(json.dumps(movies_list))
    
except FileNotFoundError:
    print(json.dumps([]))
    sys.exit(1)
except Exception as e:
    print(json.dumps({'error': str(e)}))
    sys.exit(1)

