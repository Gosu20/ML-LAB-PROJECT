# Movie Recommendation System

A full-stack MERN + ML application that recommends movies using Principal Component Analysis (PCA) and K-Nearest Neighbors (KNN) algorithm.

## 🎯 Features

- **Machine Learning Pipeline**: 
  - Data loading and cleaning from TMDB 5000 Movie Dataset
  - Feature extraction from genres, keywords, cast, and overview
  - TF-IDF vectorization
  - PCA for dimensionality reduction
  - KNN with cosine similarity for recommendations

- **Backend API**: 
  - Express.js server
  - RESTful API endpoints
  - Integration with Python ML model

- **Frontend**: 
  - React-based responsive UI
  - Movie search with autocomplete
  - Beautiful movie card display with posters
  - Similarity scores visualization

## 📋 Prerequisites

- Node.js (v14 or higher)
- Python 3.8 or higher
- npm or yarn
- pip

## 🚀 Setup Instructions

### 1. Download Dataset

1. Download the TMDB 5000 Movie Dataset from [Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
2. Extract the following files:
   - `tmdb_5000_movies.csv`
   - `tmdb_5000_credits.csv`
3. Place them in the `ml/data/` directory:
   ```
   ml/data/tmdb_5000_movies.csv
   ml/data/tmdb_5000_credits.csv
   ```

### 2. Install Python Dependencies

```bash
cd "ml"
pip install -r requirements.txt
```

### 3. Train the ML Model

```bash
cd "ml"
python train_model.py
```

This will:
- Load and clean the data
- Extract features
- Apply PCA
- Train the KNN model
- Generate visualizations
- Save the model files

**Note**: The training process may take a few minutes depending on your system.

### 4. Install Backend Dependencies

```bash
cd backend
npm install
```

### 5. Install Frontend Dependencies

```bash
cd frontend
npm install
```

## 🏃 Running the Application

### Option 1: Run Separately (Development)

1. **Start Backend Server**:
   ```bash
   cd backend
   npm start
   ```
   Server runs on `http://localhost:5000`

2. **Start Frontend** (in a new terminal):
   ```bash
   cd frontend
   npm start
   ```
   Frontend runs on `http://localhost:3000`

### Option 2: Production Build

1. **Build Frontend**:
   ```bash
   cd frontend
   npm run build
   ```

2. **Start Backend** (serves frontend build):
   ```bash
   cd backend
   npm start
   ```
   Application runs on `http://localhost:5000`

## 📁 Project Structure

```
ML project/
├── ml/
│   ├── data/                    # Dataset directory (add your CSV files here)
│   ├── train_model.py          # ML training pipeline
│   ├── get_recommendations.py  # Recommendation API script
│   ├── load_movie_data.py      # Movie data loader
│   ├── requirements.txt        # Python dependencies
│   ├── model.pkl              # Trained model (generated)
│   ├── vectorizer.pkl         # TF-IDF vectorizer (generated)
│   └── pca.pkl                # PCA model (generated)
├── backend/
│   ├── server.js              # Express server
│   └── package.json           # Node dependencies
├── frontend/
│   ├── src/
│   │   ├── App.js             # Main React component
│   │   ├── App.css            # Styles
│   │   └── index.js           # React entry point
│   ├── public/
│   └── package.json           # React dependencies
└── README.md
```

## 🔌 API Endpoints

### GET `/api/movies`
Returns list of all movies in the dataset.

### POST `/api/recommend`
Request body:
```json
{
  "movieTitle": "The Dark Knight"
}
```

Response:
```json
{
  "input_movie": {
    "title": "The Dark Knight",
    "overview": "...",
    "genres": "...",
    "poster_path": "...",
    "movie_id": 123
  },
  "recommendations": [
    {
      "title": "Batman Begins",
      "similarity": 0.85,
      "overview": "...",
      "genres": "...",
      "poster_path": "...",
      "movie_id": 456
    },
    ...
  ]
}
```

### GET `/api/health`
Health check endpoint.

## 🧪 Evaluation

The training script automatically evaluates recommendations for 3 sample movies:
- The Dark Knight
- Inception
- Toy Story

Results are displayed in the console showing:
- Input movie genres
- Top 5 recommended movies
- Similarity scores
- Genres of recommended movies

## 🎨 Features

- **Responsive Design**: Works on desktop, tablet, and mobile
- **Autocomplete**: Search suggestions as you type
- **Movie Posters**: Beautiful poster display with fallback images
- **Similarity Scores**: Visual percentage match for each recommendation
- **Error Handling**: User-friendly error messages and suggestions

## 🔧 Troubleshooting

### Model Not Found Error
- Ensure you've run `python ml/train_model.py` first
- Check that `ml/model.pkl`, `ml/vectorizer.pkl`, and `ml/pca.pkl` exist

### Dataset Not Found
- Verify CSV files are in `ml/data/` directory
- Check file names match exactly: `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`

### Python Script Errors
- Ensure all Python dependencies are installed: `pip install -r ml/requirements.txt`
- Check Python version: `python --version` (should be 3.8+)

### Backend Connection Issues
- Ensure backend server is running on port 5000
- Check CORS settings if accessing from different origin
- Verify Python scripts are executable

## 📊 Technical Details

### Machine Learning Pipeline

1. **Data Cleaning**:
   - Removes irrelevant columns (homepage, budget, status, etc.)
   - Handles missing values
   - Removes duplicate entries

2. **Feature Extraction**:
   - Extracts genres, keywords from JSON-like strings
   - Extracts top 3 cast members
   - Combines overview, genres, keywords, and cast into single text

3. **Vectorization**:
   - Uses TF-IDF Vectorizer (max_features=5000)
   - Converts text to numerical feature vectors

4. **Dimensionality Reduction**:
   - PCA with 100 components (reduced from 5000)
   - Maintains high variance retention

5. **Recommendation**:
   - KNN with 6 neighbors (5 recommendations + 1 input movie)
   - Cosine similarity metric
   - Returns top 5 similar movies

## 📝 License

This project is for educational purposes.

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

