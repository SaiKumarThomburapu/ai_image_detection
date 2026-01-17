#!/bin/bash
# Quick Start Script for AI Image Detector & Denormalization Tool
# Supports Windows (with Git Bash) and Linux/macOS

echo "======================================"
echo "AI Image Detector & Denormalization"
echo "Quick Start Setup"
echo "======================================"
echo ""

# Check Python installation
echo "[1/5] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    if ! command -v python &> /dev/null; then
        echo "❌ Python not found! Please install Python 3.8+ first."
        exit 1
    fi
    PYTHON_CMD="python"
else
    PYTHON_CMD="python3"
fi

echo "✅ Python found: $($PYTHON_CMD --version)"
echo ""

# Create virtual environment
echo "[2/5] Creating virtual environment..."
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment already exists. Skipping..."
else
    $PYTHON_CMD -m venv venv
    echo "✅ Virtual environment created"
fi
echo ""

# Activate virtual environment
echo "[3/5] Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi
echo "✅ Virtual environment activated"
echo ""

# Upgrade pip
echo "[4/5] Upgrading pip..."
$PYTHON_CMD -m pip install --upgrade pip -q
echo "✅ Pip upgraded"
echo ""

# Install requirements
echo "[5/5] Installing dependencies..."
pip install -r requirements.txt -q
echo "✅ Dependencies installed"
echo ""

echo "======================================"
echo "✅ Setup Complete!"
echo "======================================"
echo ""
echo "To run the application:"
echo ""
echo "  streamlit run ai_detector_app.py"
echo ""
echo "Then open your browser to:"
echo "  http://localhost:8501"
echo ""
