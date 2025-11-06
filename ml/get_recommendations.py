"""
Get movie recommendations from trained model
Called by Node.js backend
"""

import sys
import pickle
import json
import pandas as pd
import os

def load_recommendations(movie_title):
    """Load model and get recommendations"""
    try:
        # Get script directory and project root
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        model_path = os.path.join(script_dir, 'model.pkl')
        
        # Load saved model
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        knn_model = model_data['knn_model']
        movie_indices = model_data['movie_indices']
        movies_df = model_data['movies_df']
        feature_vectors = model_data['feature_vectors']
        
        # Find movie index
        movie_title_lower = movie_title.lower()
        
        if movie_title_lower not in movie_indices.index:
            # Try fuzzy matching
            try:
                mask = movie_indices.index.str.contains(movie_title_lower, na=False)
                similar_titles = movie_indices.index[mask]
                if len(similar_titles) > 0:
                    movie_title_lower = similar_titles[0]
                else:
                    return {
                        'error': f'Movie "{movie_title}" not found in dataset',
                        'suggestions': list(movies_df['title'].head(10))
                    }
            except Exception:
                return {
                    'error': f'Movie "{movie_title}" not found in dataset',
                    'suggestions': list(movies_df['title'].head(10))
                }
        
        movie_idx = movie_indices[movie_title_lower]
        if isinstance(movie_idx, pd.Series):
            movie_idx = movie_idx.iloc[0]
        
        # Get recommendations
        distances, indices = knn_model.kneighbors(
            [feature_vectors[movie_idx]], 
            n_neighbors=6  # 5 recommendations + 1 (the movie itself)
        )
        
        # Get input movie info
        input_movie = {
            'title': movies_df.iloc[movie_idx]['title'],
            'overview': movies_df.iloc[movie_idx]['overview'],
            'genres': movies_df.iloc[movie_idx]['genres_text'],
            'poster_path': movies_df.iloc[movie_idx].get('poster_path', ''),
            'movie_id': int(movies_df.iloc[movie_idx].get('movie_id', movie_idx))
        }
        
        # Get recommendations (excluding the movie itself)
        recommendations = []
        for i in range(1, len(indices[0])):
            idx = indices[0][i]
            similarity = 1 - distances[0][i]
            
            recommendations.append({
                'title': movies_df.iloc[idx]['title'],
                'similarity': float(similarity),
                'overview': movies_df.iloc[idx]['overview'],
                'genres': movies_df.iloc[idx]['genres_text'],
                'poster_path': movies_df.iloc[idx].get('poster_path', ''),
                'movie_id': int(movies_df.iloc[idx].get('movie_id', idx))
            })
        
        return {
            'input_movie': input_movie,
            'recommendations': recommendations
        }
        
    except FileNotFoundError:
        return {
            'error': 'Model not found. Please train the model first by running: python ml/train_model.py'
        }
    except Exception as e:
        return {
            'error': f'Error getting recommendations: {str(e)}'
        }

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(json.dumps({'error': 'Movie title required'}))
        sys.exit(1)
    
    movie_title = sys.argv[1]
    result = load_recommendations(movie_title)
    print(json.dumps(result))

