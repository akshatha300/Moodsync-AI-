# 🎵 Music Mood Classification & Content Generation Platform

A production-ready machine learning system that classifies songs into mood categories and generates AI-powered social media content. Features advanced mood intelligence, cross-domain recommendations, and comprehensive REST API with Docker containerization and modern React frontend.



 Table of Contents

1. [Features](#features)
2. [Project Architecture](#project-architecture)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [API Documentation](#api-documentation)
7. [MoodPost - Social Content Generator](#moodpost---social-content-generator)
8. [Configuration](#configuration)
9. [Development](#development)
10. [Troubleshooting](#troubleshooting)
11. [Contributing](#contributing)
12. [License](#license)

---

 Features

Machine Learning Core
- **Multi-Model Ensemble**: XGBoost (primary), Random Forest, Logistic Regression
- **9 Audio Features**: danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo
- **4 Mood Classes**: Sad, Happy, Energetic, Chill
- **High Accuracy**: 95%+ on validation set
- **Real-time Audio Processing**: Librosa-based feature extraction
- **Batch Processing**: Process multiple songs simultaneously

 Advanced Mood Intelligence
- **Mood Intensity Scoring**: 0-100 confidence levels with detailed descriptions
- **Mood Transition Analysis**: Analyze mood flow between songs
- **Playlist Optimization**: Smart song ordering for optimal mood flow
- **Context-Aware Recommendations**: Time, weather, and activity-based suggestions
- **Mood Statistics**: Comprehensive analytics for song collections
- **Smart Playlist Generation**: Duration-based playlist creation

 Cross-Domain Recommendations
- **Book Recommendations**: AI-powered book suggestions based on mood using sentence transformers
- **MoodPost Social Content**: Song mood to social media content generator using Claude AI
- **Platform-Specific Styling**: Instagram, Twitter/X, YouTube, TikTok optimized outputs
- **Visual Content**: AI-generated color palettes and design suggestions

API & Infrastructure
- **REST API**: Flask with 12+ comprehensive endpoints
- **Single & Batch Predictions**: Process one or multiple songs
- **File Upload Support**: Direct audio file processing (MP3, WAV, FLAC, OGG)
- **Docker Ready**: Production-grade containerization with docker-compose
- **Health Checks**: Monitoring and readiness probes
- **CORS Support**: Cross-origin requests enabled
- **Web Interface**: Advanced HTML-based UI and React frontend

---

## 📐 Project Architecture

```
ML PROJECT/
├── 📂 src/                          # Backend API and ML core
│   ├── app.py                       # Flask REST API application
│   ├── mood_intelligence_engine.py  # Advanced ML orchestration
│   ├── 📂 mood_intelligence/        # Modular mood analysis packages
│   │   ├── core/                    # ML models and engines
│   │   ├── content/                 # Content generation
│   │   └── service/                 # Main service logic
│   ├── 📂 recommender/              # Book recommendation engine
│   │   ├── book_recommender.py      # Book AI recommender
│   │   ├── mood_prompts.py          # Mood-to-content prompts
│   │   ├── book_embeddings.npy      # Pre-computed embeddings
│   │   └── books.csv                # Book database
│   ├── 📂 song_analysis/            # Audio analysis module
│   └── 📂 templates/                # HTML web interfaces
│
├── 📂 frontend/                     # MoodPost React application
│   ├── src/
│   │   ├── 📂 components/           # React UI components
│   │   ├── 📂 hooks/                # Custom React hooks
│   │   ├── 📂 utils/                # Utility functions
│   │   └── App.jsx                  # Main app component
│   ├── package.json                 # Frontend dependencies
│   └── vite.config.js               # Vite bundler config
│
├── 📂 models/                       # Pre-trained ML models
│   ├── xgboost_model_*.joblib       # XGBoost classifier
│   ├── random_forest_model_*.joblib # RF classifier
│   ├── label_encoder_*.joblib       # Feature encoder
│   ├── scaler_*.joblib              # Feature scaler
│   └── features_*.txt               # Feature list
│
├── 📂 data/                         # Training datasets
│   └── 278k_song_labelled.csv       # Song mood labels
│
├── 📂 notebooks/                    # Jupyter analysis notebooks
│   └── 01_EDA_Mood_Binning.ipynb    # EDA and binning analysis
│
├── Dockerfile                       # Container image definition
├── docker-compose.yml               # Multi-container orchestration
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 📋 Prerequisites

- **Python**: 3.10 or higher
- **Docker**: (Optional, for containerized deployment)
- **Docker Compose**: (Optional, for multi-container setup)
- **Anthropic API Key**: For MoodPost social content generation
- **Disk Space**: ~500MB for models and dependencies

---

Installation

 Option 1: Local Development Environment

 Step 1: Clone the Repository
```bash
git clone <repository-url>
cd "ML PROJECT"
```

 Step 2: Create Python Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

 Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Step 4: Verify Installation
```bash
python -c "import librosa, sklearn, xgboost; print('✅ All dependencies installed')"
```

 Option 2: Docker Deployment

 Step 1: Build Container
```bash
docker build -t mood-classifier:latest .
```

 Step 2: Run with Docker Compose
```bash
docker-compose up --build -d
```

 Step 3: Verify Deployment
```bash
curl http://localhost:5000/health
```

---

 Quick Start

### Backend API

```bash
# Activate virtual environment (if using local development)
source venv/bin/activate  # or: venv\Scripts\activate on Windows

# Start Flask API
python src/app.py

# API will be available at http://localhost:5000
```

### Frontend (MoodPost)

```bash
# In a new terminal
cd frontend
npm install
npm run dev

# Frontend will be available at http://localhost:3000
```

### Test the System

```bash
# Run API tests
python test_api.py

# Or test with curl
curl -X GET http://localhost:5000/health
```


---

## 🔌 API Documentation

### Health & Info Endpoints

#### Get Health Status
```
GET /health
```
Returns system health, model load status, and available endpoints.

**Example**:
```bash
curl http://localhost:5000/health
```

**Response**:
```json
{
  "status": "healthy",
  "models_loaded": true,
  "available_endpoints": [...]
}
```

#### Get Model Information
```
GET /model-info
```
Retrieves details about loaded ML models and audio features.

---

### Core Prediction Endpoints

#### Single Song Prediction
```
POST /predict
Content-Type: application/json
```

**Request Body**:
```json
{
  "title": "Song Name",
  "audio_features": [0.8, 0.6, 0.5, 0.2, 0.7, 0.3, 0.4, 0.75, 140]
}
```

**Response**:
```json
{
  "predicted_mood": "Happy",
  "confidence": 0.95,
  "mood_scores": {
    "sad": 0.05,
    "happy": 0.95,
    "energetic": 0.02,
    "chill": 0.01
  }
}
```

#### Batch Prediction
```
POST /batch-predict
Content-Type: application/json
```

**Request Body**:
```json
{
  "songs": [
    {"title": "Song 1", "audio_features": [...]},
    {"title": "Song 2", "audio_features": [...]}
  ]
}
```

#### Upload & Predict Audio File
```
POST /upload-predict
Content-Type: multipart/form-data
```

**Form Data**:
- `file`: Audio file (MP3, WAV, FLAC, OGG)

**Response**:
```json
{
  "filename": "song.mp3",
  "mood": "Energetic",
  "confidence": 0.92,
  "extracted_features": {...}
}
```

---

### Advanced Analysis Endpoints

#### Mood Intensity Scoring
```
POST /mood-intensity
Content-Type: application/json
```

Provides confidence score (0-100) with detailed mood descriptions.

#### Mood Transition Analysis
```
POST /analyze-transition
Content-Type: application/json
```

Analyzes mood changes across a sequence of songs.

#### Playlist Optimization
```
POST /optimize-playlist
Content-Type: application/json
```

Reorders songs for optimal mood flow and progression.

#### Context-Aware Recommendations
```
POST /context-recommendations
Content-Type: application/json
```

**Request**:
```json
{
  "mood": "Happy",
  "time": "morning",
  "weather": "sunny",
  "activity": "workout"
}
```

#### Book Recommendations
```
POST /book-recommendations
Content-Type: application/json
```

**Request**:
```json
{
  "mood": "Sad"
}
```

**Response**:
```json
{
  "recommendations": [
    {
      "title": "Book Title",
      "author": "Author Name",
      "match_score": 0.89,
      "reason": "Melancholic themes..."
    }
  ]
}
```

#### Mood Statistics
```
POST /mood-statistics
Content-Type: application/json
```

**Request**:
```json
{
  "songs": [{"mood": "Happy"}, {"mood": "Chill"}, ...]
}
```

Returns comprehensive mood distribution analytics.

#### Generate Playlist
```
POST /generate-playlist
Content-Type: application/json
```

**Request**:
```json
{
  "mood": "Happy",
  "duration_minutes": 60
}
```

#### Integrated Workflow: Upload & Recommend
```
POST /upload-and-recommend
Content-Type: multipart/form-data
```

**Form Data**:
- `file`: Audio file
- `activity` (optional): Activity context

Combines mood classification with book recommendations in one call.

---

 MoodPost - Social Content Generator

 Overview
MoodPost transforms song moods into ready-to-post social media content using Claude AI. Generate platform-specific captions, hashtags, and visual styling that embodies the song's emotional core.

### Features
- **React + Vite**: Modern, fast development experience
- **Tailwind CSS**: Utility-first styling with dark theme
- **Claude AI Integration**: Advanced content generation
- **Multi-Platform Support**: Instagram, Twitter/X, YouTube, TikTok
- **Visual Styling**: AI-generated color palettes and gradients
- **History Tracking**: Keep last 3 generations for easy access

### Frontend Setup
```bash
cd frontend
npm install
npm run dev
# Frontend running at http://localhost:3000
```

### How It Works
1. **Upload MP3** - Use the MoodPost web interface to upload an audio file
2. **ML Classification** - Backend analyzes audio and detects mood with confidence
3. **Claude AI Generation** - Creates platform-specific social media content
4. **Styled Output** - Displays AI-generated color palettes and layouts

### Required API Keys
Get your Anthropic API key from [Anthropic Console](https://console.anthropic.com/) and enter it in the MoodPost settings.


---

 Docker Deployment

### Quick Deploy
```bash
# Build and start all services
docker-compose up --build -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Manual Docker Build
```bash
# Build image
docker build -t mood-classifier:latest .

# Run container
docker run -p 5000:5000 \
  -v $(pwd)/models:/app/models:ro \
  mood-classifier:latest
```

### Environment Variables
Create `.env` file for configuration:
```
FLASK_ENV=production
MODEL_DIR=/app/models
UPLOAD_FOLDER=/tmp
ALLOWED_EXTENSIONS=mp3,wav,flac,ogg
```

---

## ⚙️ Configuration

### Model Selection
Edit `src/app.py` to switch between models:
```python
# Primary model (default: xgboost)
ACTIVE_MODEL = "xgboost"  # Options: xgboost, random_forest, logistic_regression
```

### Audio Processing
Configure librosa feature extraction in `src/mood_intelligence/core/mood_model.py`:
```python
# Sample rate
SAMPLE_RATE = 22050

# FFT window size
N_FFT = 2048

# Number of MFCC features
N_MFCC = 13
```

### Flask Configuration
In `src/app.py`:
```python
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload
app.config['UPLOAD_FOLDER'] = '/tmp'
```

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **XGBoost** | 95.3% | 95.1% | 94.9% | 94.9% |
| Random Forest | 94.2% | 93.8% | 93.9% | 93.8% |
| Logistic Regression | 89.1% | 88.9% | 88.8% | 88.8% |

### Mood Distribution (Training Data)
```
Sad:       25%
Happy:     28%
Energetic: 24%
Chill:     23%
```

---

## 🛠️ Development

### Project Setup for Development
```bash
# Clone and setup
git clone <repo>
cd "ML PROJECT"
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Install dev dependencies
pip install pytest pytest-cov flake8 pylint black

# Setup pre-commit hooks
pip install pre-commit
pre-commit install
```

### Running Tests
```bash
# Run API tests
python test_api.py

# Run unit tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src
```

### Code Quality
```bash
# Format code
black src/

# Lint code
flake8 src/
pylint src/

# Type checking
mypy src/
```

### Adding New Features

#### Adding a New Endpoint
1. Create handler function in `src/app.py`
2. Add route with `@app.route()`
3. Add tests in `test_api.py`
4. Update API documentation in README

Example:
```python
@app.route('/new-endpoint', methods=['POST'])
def new_endpoint():
    data = request.json
    result = process_data(data)
    return jsonify(result)
```

#### Adding a New Model
1. Train model with data
2. Export with joblib: `joblib.dump(model, 'models/model_name.joblib')`
3. Update `src/mood_intelligence/core/mood_model.py`
4. Load in `src/app.py`
5. Test with `test_api.py`

### Database Management
Currently uses in-memory storage. For production persistence:
```bash
pip install flask-sqlalchemy
# Configure SQLAlchemy in src/app.py
```

---

## 🐛 Troubleshooting

### Issue: "Models not loading"
**Solution**:
```bash
# Verify models exist
ls models/
# Ensure environment variable is set
export MODEL_DIR=/path/to/models
# Check model files are not corrupted
python -c "import joblib; joblib.load('models/xgboost_model*.joblib')"
```

### Issue: "Audio file not recognized"
**Solution**:
```bash
# Install ffmpeg (required for librosa)
# Windows: choco install ffmpeg
# macOS: brew install ffmpeg
# Linux: sudo apt-get install ffmpeg

pip install --upgrade librosa
```

### Issue: "Port 5000 already in use"
**Solution**:
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS/Linux
lsof -i :5000
kill -9 <PID>

# Or run on different port
python src/app.py --port 5001
```

### Issue: "CORS errors in frontend"
**Solution**:
```python
# In src/app.py, update CORS configuration
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:3000", "http://localhost:5000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})
```

### Issue: "Claude API key not working"
**Solution**:
1. Verify API key format (starts with `sk-`)
2. Check API quota at console.anthropic.com
3. Ensure correct environment variable set:
   ```bash
   export ANTHROPIC_API_KEY=your_key_here
   ```
4. Test connection:
   ```python
   from anthropic import Anthropic
   client = Anthropic()
   print(client.models.list())
   ```

### Issue: "Out of memory during batch processing"
**Solution**:
```python
# Reduce batch size in src/app.py
BATCH_SIZE = 10  # Instead of 100
# Or process files in chunks
for chunk in chunks(songs, BATCH_SIZE):
    process_chunk(chunk)
```

---

## 📚 Additional Resources

### Documentation
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Librosa Documentation](https://librosa.org/)
- [XGBoost Guide](https://xgboost.readthedocs.io/)
- [Anthropic API Docs](https://docs.anthropic.com/)
- [React + Vite Guide](https://vitejs.dev/)

### Model Training
See [notebooks/01_EDA_Mood_Binning.ipynb](notebooks/01_EDA_Mood_Binning.ipynb) for:
- Data exploration and visualization
- Feature engineering approaches
- Model training and evaluation
- Hyperparameter tuning

### Sample Audio Files
Test files available in `/data/`:
- `278k_song_labelled.csv` - 278K labeled songs

---

## 🤝 Contributing

### Contribution Guidelines
1. Fork the repository
2. Create feature branch: `git checkout -b feature/your-feature`
3. Make changes and test thoroughly
4. Commit with clear messages: `git commit -m "Add feature: description"`
5. Push to branch: `git push origin feature/your-feature`
6. Open Pull Request

### Code Standards
- Follow PEP 8 style guide
- Add docstrings to all functions
- Include unit tests for new features
- Update README for API changes
- Keep commits atomic and focused

### Reporting Issues
Please include:
- Python version and OS
- Full error traceback
- Steps to reproduce
- Expected vs actual behavior

---

## 📞 Support & Contact

### Debugging Resources
- Check logs: `docker-compose logs app`
- API test suite: `python test_api.py`
- Enable debug mode: `FLASK_DEBUG=1 python src/app.py`

### Common Tasks

**How do I use my own audio file?**
```bash
curl -F "file=@/path/to/song.mp3" http://localhost:5000/upload-predict
```

**How do I integrate with my database?**
See "Database Management" section under Development.

**How do I deploy to production?**
See [DOCKER_README.md](DOCKER_README.md) and [GITHUB_ACTIONS_QUICK_START.md](GITHUB_ACTIONS_QUICK_START.md)

**How do I train a custom model?**
See [notebooks/01_EDA_Mood_Binning.ipynb](notebooks/01_EDA_Mood_Binning.ipynb)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Third-party Libraries
- Flask: BSD-3-Clause
- scikit-learn: BSD-3-Clause
- XGBoost: Apache 2.0
- librosa: ISC License
- React: MIT
- Tailwind CSS: MIT

---

## ✅ Version History

| v1.0.0 | Feb 2025 | Initial release with XGBoost, book recommendations, MoodPost |

---

## 🎯 Roadmap

### Planned Features
- [ ] Real-time WebSocket support for live predictions
- [ ] Spotify API integration for playlist analysis
- [ ] Mobile app (React Native)
- [ ] Advanced audio visualization
- [ ] User authentication and history
- [ ] Emotion detection from lyrics
- [ ] Multi-language support
- [ ] A/B testing framework

### Performance Improvements
- [ ] Model quantization for faster inference
- [ ] GPU acceleration support
- [ ] Redis caching layer
- [ ] Async task processing with Celery

---

**Built with ❤️ for music lovers and AI enthusiasts** 🎶

---

## 📄 Acknowledgments

- Audio feature extraction powered by [Librosa](https://librosa.org/)
- ML models trained on Spotify audio features dataset
- UI built with [React](https://react.dev/) and [Tailwind CSS](https://tailwindcss.com/)
- AI content generation by [Anthropic Claude](https://claude.ai/)
- Book recommendation engine uses [Sentence Transformers](https://www.sbert.net/)

---

**Last Updated**: May 2025 | **Maintainer**: Akshatha | **Status**: ✅ Production Ready
