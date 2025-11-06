import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

function App() {
  const [searchTerm, setSearchTerm] = useState('');
  const [movies, setMovies] = useState([]);
  const [recommendations, setRecommendations] = useState(null);
  const [inputMovie, setInputMovie] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [allMovies, setAllMovies] = useState([]);

  useEffect(() => {
    // Load all movies for autocomplete
    axios.get(`${API_URL}/movies`)
      .then(response => {
        setAllMovies(response.data);
      })
      .catch(err => {
        console.error('Error loading movies:', err);
      });
  }, []);

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!searchTerm.trim()) return;

    setLoading(true);
    setError(null);
    setRecommendations(null);
    setInputMovie(null);

    try {
      const response = await axios.post(`${API_URL}/recommend`, {
        movieTitle: searchTerm
      });

      if (response.data.error) {
        setError(response.data.error);
        if (response.data.suggestions) {
          setMovies(response.data.suggestions);
        }
      } else {
        setInputMovie(response.data.input_movie);
        setRecommendations(response.data.recommendations);
      }
    } catch (err) {
      setError('Failed to get recommendations. Please try again.');
      console.error('Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const getPosterUrl = (posterPath) => {
    if (!posterPath || posterPath === 'nan') {
      return 'https://via.placeholder.com/300x450?text=No+Poster';
    }
    return `https://image.tmdb.org/t/p/w500${posterPath}`;
  };

  const filteredMovies = allMovies.filter(movie =>
    movie.title.toLowerCase().includes(searchTerm.toLowerCase())
  ).slice(0, 5);

  return (
    <div className="App">
      <header className="App-header">
        <div className="container">
          <h1>🎬 Movie Recommendation System</h1>
          <p className="subtitle">Powered by PCA + KNN Machine Learning</p>
          
          <form onSubmit={handleSearch} className="search-form">
            <div className="search-container">
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search for a movie..."
                className="search-input"
                list="movie-suggestions"
              />
              <datalist id="movie-suggestions">
                {filteredMovies.map((movie, idx) => (
                  <option key={idx} value={movie.title} />
                ))}
              </datalist>
              <button 
                type="submit" 
                className="search-button"
                disabled={loading || !searchTerm.trim()}
              >
                {loading ? 'Searching...' : 'Get Recommendations'}
              </button>
            </div>
          </form>

          {error && (
            <div className="error-message">
              <p>{error}</p>
              {movies.length > 0 && (
                <div className="suggestions">
                  <p>Did you mean one of these?</p>
                  <ul>
                    {movies.map((movie, idx) => (
                      <li key={idx} onClick={() => setSearchTerm(movie)}>
                        {movie}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {inputMovie && (
            <div className="input-movie">
              <h2>Selected Movie</h2>
              <div className="movie-card featured">
                <img 
                  src={getPosterUrl(inputMovie.poster_path)} 
                  alt={inputMovie.title}
                  onError={(e) => {
                    e.target.src = 'https://via.placeholder.com/300x450?text=No+Poster';
                  }}
                />
                <div className="movie-info">
                  <h3>{inputMovie.title}</h3>
                  <p className="genres">{inputMovie.genres}</p>
                  <p className="overview">{inputMovie.overview}</p>
                </div>
              </div>
            </div>
          )}

          {recommendations && (
            <div className="recommendations">
              <h2>🎯 Top 5 Similar Movies</h2>
              <div className="movies-grid">
                {recommendations.map((movie, idx) => (
                  <div key={idx} className="movie-card">
                    <div className="similarity-badge">
                      {(movie.similarity * 100).toFixed(1)}% match
                    </div>
                    <img 
                      src={getPosterUrl(movie.poster_path)} 
                      alt={movie.title}
                      onError={(e) => {
                        e.target.src = 'https://via.placeholder.com/300x450?text=No+Poster';
                      }}
                    />
                    <div className="movie-info">
                      <h3>{movie.title}</h3>
                      <p className="genres">{movie.genres}</p>
                      <p className="overview">{movie.overview}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </header>
    </div>
  );
}

export default App;

