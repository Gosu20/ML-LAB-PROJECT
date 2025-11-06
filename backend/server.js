const express = require('express');
const cors = require('cors');
const path = require('path');
const { spawn } = require('child_process');
const fs = require('fs');

const app = express();
const PORT = process.env.PORT || 5000;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, '../frontend/build')));

// Store for movie data cache
let movieDataCache = null;

// Load movie data from Python
function loadMovieData() {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, '../ml/load_movie_data.py');
    const python = spawn('python3', [scriptPath]);
    let data = '';
    let error = '';

    python.stdout.on('data', (chunk) => {
      data += chunk.toString();
    });

    python.stderr.on('data', (chunk) => {
      error += chunk.toString();
    });

    python.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python script failed: ${error || 'Unknown error'}`));
      } else {
        try {
          const movieData = JSON.parse(data);
          resolve(movieData);
        } catch (e) {
          reject(new Error(`Failed to parse movie data: ${e.message}`));
        }
      }
    });
  });
}

// Initialize movie data cache on startup
loadMovieData()
  .then((data) => {
    movieDataCache = data;
    console.log(`Loaded ${data.length} movies into cache`);
  })
  .catch((err) => {
    console.error('Error loading movie data:', err);
  });

// API Routes
app.get('/api/movies', async (req, res) => {
  try {
    if (!movieDataCache) {
      movieDataCache = await loadMovieData();
    }
    res.json(movieDataCache);
  } catch (error) {
    console.error('Error fetching movies:', error);
    res.status(500).json({ error: 'Failed to fetch movies' });
  }
});

app.post('/api/recommend', async (req, res) => {
  try {
    const { movieTitle } = req.body;

    if (!movieTitle) {
      return res.status(400).json({ error: 'Movie title is required' });
    }

    // Call Python script to get recommendations
    const scriptPath = path.join(__dirname, '../ml/get_recommendations.py');
    const python = spawn('python3', [scriptPath, movieTitle]);
    let data = '';
    let error = '';

    python.stdout.on('data', (chunk) => {
      data += chunk.toString();
    });

    python.stderr.on('data', (chunk) => {
      error += chunk.toString();
    });

    python.on('close', (code) => {
      if (code !== 0) {
        console.error('Python script error:', error);
        return res.status(500).json({ 
          error: 'Failed to get recommendations',
          details: error 
        });
      }

      try {
        const recommendations = JSON.parse(data);
        res.json(recommendations);
      } catch (e) {
        console.error('Parse error:', e);
        res.status(500).json({ 
          error: 'Failed to parse recommendations',
          details: e.message 
        });
      }
    });
  } catch (error) {
    console.error('Error getting recommendations:', error);
    res.status(500).json({ error: 'Internal server error' });
  }
});

// Health check
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

// Serve React app
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, '../frontend/build', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
  console.log(`API available at http://localhost:${PORT}/api`);
});

