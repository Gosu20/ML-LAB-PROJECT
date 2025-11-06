"""
Movie Recommendation System using PCA + KNN
Data Loading, Cleaning, Feature Extraction, and Model Training
"""

import pandas as pd
import numpy as np
import ast
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class MovieRecommender:
    def __init__(self):
        self.movies_df = None
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.pca = PCA(n_components=100)  # Reduced from 5000 to 100 for better performance
        self.knn_model = None
        self.feature_vectors = None
        self.movie_indices = None
        
    def load_data(self, movies_path, credits_path):
        """Load and merge TMDB datasets"""
        print("Loading datasets...")
        movies_df = pd.read_csv(movies_path)
        credits_df = pd.read_csv(credits_path)
        
        print(f"Movies shape: {movies_df.shape}")
        print(f"Credits shape: {credits_df.shape}")
        
        # Merge on title
        self.movies_df = movies_df.merge(credits_df, on='title', how='inner')
        print(f"Merged dataset shape: {self.movies_df.shape}")
        
        return self.movies_df
    
    def clean_data(self):
        """Remove irrelevant columns and handle missing values"""
        print("\nCleaning data...")
        
        # Remove irrelevant columns
        columns_to_remove = ['homepage', 'budget', 'status', 'original_language', 
                           'spoken_languages', 'production_companies', 
                           'production_countries', 'release_date', 'revenue',
                           'runtime', 'tagline', 'video', 'vote_average', 'vote_count']
        
        # Only remove columns that exist
        existing_cols_to_remove = [col for col in columns_to_remove if col in self.movies_df.columns]
        self.movies_df = self.movies_df.drop(columns=existing_cols_to_remove, errors='ignore')
        
        # Handle missing values
        self.movies_df['overview'] = self.movies_df['overview'].fillna('')
        self.movies_df['genres'] = self.movies_df['genres'].fillna('[]')
        self.movies_df['keywords'] = self.movies_df['keywords'].fillna('[]')
        self.movies_df['cast'] = self.movies_df['cast'].fillna('[]')
        
        # Remove duplicates
        initial_count = len(self.movies_df)
        self.movies_df = self.movies_df.drop_duplicates(subset=['title'], keep='first')
        print(f"Removed {initial_count - len(self.movies_df)} duplicate entries")
        
        print(f"Final dataset shape: {self.movies_df.shape}")
        return self.movies_df
    
    def extract_features(self):
        """Extract text features from genres, keywords, cast, and overview"""
        print("\nExtracting features...")
        
        def get_text_from_column(column_data):
            """Extract text from JSON-like string columns"""
            if isinstance(column_data, str):
                try:
                    data_list = ast.literal_eval(column_data)
                    if isinstance(data_list, list):
                        return ' '.join([item.get('name', '') for item in data_list if isinstance(item, dict)])
                    return ''
                except:
                    return ''
            return ''
        
        # Extract genres
        print("Processing genres...")
        self.movies_df['genres_text'] = self.movies_df['genres'].apply(get_text_from_column)
        
        # Extract keywords
        print("Processing keywords...")
        self.movies_df['keywords_text'] = self.movies_df['keywords'].apply(get_text_from_column)
        
        # Extract cast (top 3 actors)
        print("Processing cast...")
        def get_top_cast(column_data):
            if isinstance(column_data, str):
                try:
                    cast_list = ast.literal_eval(column_data)
                    if isinstance(cast_list, list):
                        top_3 = [item.get('name', '') for item in cast_list[:3] if isinstance(item, dict)]
                        return ' '.join(top_3)
                    return ''
                except:
                    return ''
            return ''
        
        self.movies_df['cast_text'] = self.movies_df['cast'].apply(get_top_cast)
        
        # Combine all features
        self.movies_df['combined_features'] = (
            self.movies_df['overview'] + ' ' +
            self.movies_df['genres_text'] + ' ' +
            self.movies_df['keywords_text'] + ' ' +
            self.movies_df['cast_text']
        )
        
        print(f"Feature extraction complete. Sample feature length: {len(self.movies_df.iloc[0]['combined_features'])}")
        
        return self.movies_df
    
    def vectorize_features(self):
        """Convert text features to numerical vectors using TF-IDF"""
        print("\nVectorizing features...")
        
        # Fit and transform using TF-IDF
        self.feature_vectors = self.vectorizer.fit_transform(self.movies_df['combined_features'])
        print(f"TF-IDF vector shape: {self.feature_vectors.shape}")
        
        return self.feature_vectors
    
    def apply_pca(self):
        """Apply PCA for dimensionality reduction"""
        print("\nApplying PCA...")
        
        # Convert sparse matrix to dense for PCA
        feature_matrix = self.feature_vectors.toarray()
        
        # Fit PCA
        self.feature_vectors = self.pca.fit_transform(feature_matrix)
        print(f"PCA reduced shape: {self.feature_vectors.shape}")
        print(f"Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.4f}")
        
        return self.feature_vectors
    
    def build_knn_model(self, n_neighbors=6):
        """Build KNN model using cosine similarity"""
        print(f"\nBuilding KNN model with {n_neighbors} neighbors...")
        
        # Use cosine similarity metric
        self.knn_model = NearestNeighbors(
            n_neighbors=n_neighbors, 
            metric='cosine', 
            algorithm='brute'
        )
        self.knn_model.fit(self.feature_vectors)
        
        # Create movie index mapping
        self.movie_indices = pd.Series(
            self.movies_df.index, 
            index=self.movies_df['title'].str.lower()
        ).drop_duplicates()
        
        print("KNN model built successfully!")
        return self.knn_model
    
    def visualize_clusters(self, n_components=2):
        """Visualize movie clusters using PCA"""
        print(f"\nVisualizing clusters with {n_components} components...")
        
        if n_components == 2:
            pca_vis = PCA(n_components=2)
            vectors_2d = pca_vis.fit_transform(self.feature_vectors)
            
            plt.figure(figsize=(12, 8))
            scatter = plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], 
                                 alpha=0.5, s=20, c=range(len(vectors_2d)), cmap='viridis')
            plt.xlabel('PCA Component 1')
            plt.ylabel('PCA Component 2')
            plt.title('Movie Clusters Visualization (2D PCA)')
            plt.colorbar(scatter, label='Movie Index')
            plt.tight_layout()
            script_dir = os.path.dirname(os.path.abspath(__file__))
            viz_path = os.path.join(script_dir, 'movie_clusters_2d.png')
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {viz_path}")
            plt.close()
        
        elif n_components == 3:
            from mpl_toolkits.mplot3d import Axes3D
            pca_vis = PCA(n_components=3)
            vectors_3d = pca_vis.fit_transform(self.feature_vectors)
            
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(vectors_3d[:, 0], vectors_3d[:, 1], vectors_3d[:, 2], 
                      alpha=0.5, s=20, c=range(len(vectors_3d)), cmap='viridis')
            ax.set_xlabel('PCA Component 1')
            ax.set_ylabel('PCA Component 2')
            ax.set_zlabel('PCA Component 3')
            ax.set_title('Movie Clusters Visualization (3D PCA)')
            script_dir = os.path.dirname(os.path.abspath(__file__))
            viz_path = os.path.join(script_dir, 'movie_clusters_3d.png')
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {viz_path}")
            plt.close()
    
    def get_recommendations(self, movie_title, n_recommendations=5):
        """Get top N similar movies"""
        movie_title_lower = movie_title.lower()
        
        if movie_title_lower not in self.movie_indices.index:
            # Try fuzzy matching
            similar_titles = self.movie_indices.index[
                self.movie_indices.index.str.contains(movie_title_lower, na=False)
            ]
            if len(similar_titles) > 0:
                movie_title_lower = similar_titles[0]
            else:
                return None, "Movie not found in dataset"
        
        movie_idx = self.movie_indices[movie_title_lower]
        if isinstance(movie_idx, pd.Series):
            movie_idx = movie_idx.iloc[0]
        
        # Get recommendations using KNN
        distances, indices = self.knn_model.kneighbors(
            [self.feature_vectors[movie_idx]], 
            n_neighbors=n_recommendations + 1
        )
        
        # Exclude the movie itself (first result)
        recommendations = []
        for i in range(1, len(indices[0])):
            idx = indices[0][i]
            similarity = 1 - distances[0][i]  # Convert distance to similarity
            recommendations.append({
                'title': self.movies_df.iloc[idx]['title'],
                'similarity': float(similarity),
                'overview': self.movies_df.iloc[idx]['overview'],
                'genres': self.movies_df.iloc[idx]['genres_text'],
                'poster_path': self.movies_df.iloc[idx].get('poster_path', ''),
                'movie_id': int(self.movies_df.iloc[idx].get('movie_id', idx))
            })
        
        return recommendations, None
    
    def evaluate_samples(self, sample_movies):
        """Evaluate recommendations for sample movies"""
        print("\n" + "="*60)
        print("EVALUATION: Sample Movie Recommendations")
        print("="*60)
        
        for movie in sample_movies:
            print(f"\n{'='*60}")
            print(f"Input Movie: {movie}")
            print(f"{'='*60}")
            
            recommendations, error = self.get_recommendations(movie)
            
            if error:
                print(f"Error: {error}")
                continue
            
            # Get input movie info
            movie_title_lower = movie.lower()
            if movie_title_lower in self.movie_indices.index:
                movie_idx = self.movie_indices[movie_title_lower]
                if isinstance(movie_idx, pd.Series):
                    movie_idx = movie_idx.iloc[0]
                input_genres = self.movies_df.iloc[movie_idx]['genres_text']
                print(f"Genres: {input_genres}")
            
            print(f"\nTop 5 Recommendations:")
            for i, rec in enumerate(recommendations, 1):
                print(f"\n{i}. {rec['title']}")
                print(f"   Similarity: {rec['similarity']:.4f}")
                print(f"   Genres: {rec['genres']}")
                print(f"   Overview: {rec['overview'][:100]}...")
        
        print("\n" + "="*60)
    
    def save_model(self, model_path=None, vectorizer_path=None, 
                   pca_path=None, data_path=None):
        """Save trained model and data"""
        print("\nSaving model and data...")
        
        # Get script directory for saving files
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        if model_path is None:
            model_path = os.path.join(script_dir, 'model.pkl')
        if vectorizer_path is None:
            vectorizer_path = os.path.join(script_dir, 'vectorizer.pkl')
        if pca_path is None:
            pca_path = os.path.join(script_dir, 'pca.pkl')
        
        model_data = {
            'knn_model': self.knn_model,
            'movie_indices': self.movie_indices,
            'movies_df': self.movies_df[['title', 'overview', 'genres_text', 'poster_path', 'movie_id']],
            'feature_vectors': self.feature_vectors
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        with open(pca_path, 'wb') as f:
            pickle.dump(self.pca, f)
        
        print(f"Model saved to {model_path}")
        print(f"Vectorizer saved to {vectorizer_path}")
        print(f"PCA saved to {pca_path}")


def main():
    """Main training pipeline"""
    print("="*60)
    print("Movie Recommendation System - Training Pipeline")
    print("="*60)
    
    # Initialize recommender
    recommender = MovieRecommender()
    
    # Load data - use absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    movies_path = os.path.join(data_dir, 'tmdb_5000_movies.csv')
    credits_path = os.path.join(data_dir, 'tmdb_5000_credits.csv')
    
    try:
        recommender.load_data(movies_path, credits_path)
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please ensure the dataset files are in ml/data/ directory")
        print("Download from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
        return
    
    # Clean data
    recommender.clean_data()
    
    # Extract features
    recommender.extract_features()
    
    # Vectorize
    recommender.vectorize_features()
    
    # Apply PCA
    recommender.apply_pca()
    
    # Build KNN model
    recommender.build_knn_model(n_neighbors=6)
    
    # Visualize clusters
    recommender.visualize_clusters(n_components=2)
    
    # Save model
    recommender.save_model()
    
    # Evaluate with sample movies
    sample_movies = ['The Dark Knight', 'Inception', 'Toy Story']
    recommender.evaluate_samples(sample_movies)
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()

