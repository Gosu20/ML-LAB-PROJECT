#!/bin/bash

# Quick Start Script for Movie Recommendation System

echo "🎬 Movie Recommendation System - Quick Start"
echo "=============================================="

# Check if dataset exists
if [ ! -f "ml/data/tmdb_5000_movies.csv" ] || [ ! -f "ml/data/tmdb_5000_credits.csv" ]; then
    echo "❌ Dataset files not found!"
    echo "Please download TMDB 5000 Movie Dataset from Kaggle and place files in ml/data/"
    echo "Files needed:"
    echo "  - ml/data/tmdb_5000_movies.csv"
    echo "  - ml/data/tmdb_5000_credits.csv"
    exit 1
fi

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found. Please install Python 3.8+"
    exit 1
fi

# Check Node
if ! command -v node &> /dev/null; then
    echo "❌ Node.js not found. Please install Node.js v14+"
    exit 1
fi

echo ""
echo "1️⃣  Installing Python dependencies..."
cd ml
pip install -r requirements.txt

echo ""
echo "2️⃣  Training ML model..."
python3 train_model.py

if [ ! -f "model.pkl" ]; then
    echo "❌ Model training failed!"
    exit 1
fi

echo ""
echo "3️⃣  Installing backend dependencies..."
cd ../backend
npm install

echo ""
echo "4️⃣  Installing frontend dependencies..."
cd ../frontend
npm install

echo ""
echo "✅ Setup complete!"
echo ""
echo "To run the application:"
echo "  Terminal 1: cd backend && npm start"
echo "  Terminal 2: cd frontend && npm start"
echo ""
echo "Or build for production:"
echo "  cd frontend && npm run build"
echo "  cd ../backend && npm start"

