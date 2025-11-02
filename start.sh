#!/bin/bash

# RAG Input Prediction App - Start Script

echo "========================================="
echo "  RAG Input Prediction App"
echo "  Powered by Gemini API & ruri-v3-30m"
echo "========================================="
echo ""

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚠️  .env file not found!"
    echo "Creating .env from .env.example..."
    cp .env.example .env
    echo ""
    echo "Please edit .env file and add your Gemini API key:"
    echo "  GEMINI_API_KEY=your_actual_api_key_here"
    echo ""
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✅ Virtual environment created"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r backend/requirements.txt --quiet

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 Starting server..."
echo "   URL: http://localhost:8000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Set environment variables for M1/M2 Mac compatibility
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Start the server
cd backend
python main.py
