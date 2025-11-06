# Quick Setup Guide

## Step-by-Step Setup

### 1. Download Dataset
```bash
# Create data directory
mkdir -p ml/data

# Download from Kaggle and place files:
# - ml/data/tmdb_5000_movies.csv
# - ml/data/tmdb_5000_credits.csv
```

### 2. Install Python Dependencies
```bash
cd ml
pip install -r requirements.txt
```

### 3. Train the Model
```bash
# From ml directory
python train_model.py

# Or from project root
cd ml && python train_model.py
```

This creates:
- `ml/model.pkl` - Trained KNN model
- `ml/vectorizer.pkl` - TF-IDF vectorizer
- `ml/pca.pkl` - PCA transformer
- `ml/movie_clusters_2d.png` - Visualization

### 4. Install Node Dependencies
```bash
# Backend
cd backend
npm install

# Frontend
cd ../frontend
npm install
```

### 5. Run the Application

**Development Mode (Recommended):**
```bash
# Terminal 1 - Backend
cd backend
npm start

# Terminal 2 - Frontend
cd frontend
npm start
```

**Production Mode:**
```bash
# Build frontend
cd frontend
npm run build

# Start backend (serves frontend)
cd ../backend
npm start
```

## Verify Setup

1. Check model files exist:
   ```bash
   ls ml/*.pkl
   ```

2. Test backend:
   ```bash
   curl http://localhost:5000/api/health
   ```

3. Open browser:
   - Development: http://localhost:3000
   - Production: http://localhost:5000

## Troubleshooting

### Python Issues
- Use `python3` instead of `python`
- Ensure pandas, scikit-learn are installed
- Check Python version: `python3 --version` (need 3.8+)

### Node Issues
- Use Node.js v14 or higher
- Clear node_modules and reinstall if needed

### Path Issues
- Run scripts from correct directories
- Check file paths in error messages

