# ReviewGen — Facial Emotion–Driven Synthetic Review Generation with RAG-Based Insights 🎬

A Django-based application for generating, analyzing, and managing cinema reviews using AI-powered emotion detection and semantic search with embeddings.

## ✨ Features

- **Emotion Analysis**: Detect emotions from audience using Deepface
- **Semantic Search**: ChromaDB integration for intelligent review search using embeddings
- **Sentiment Analysis**: Summary generation of all reviews per movie
- **AI Components**: Integration with LangChain and Hugging Face opensource models
- **User Interface**: Clean, responsive web interface

## 🛠️ Tech Stack

- **Backend**: Django
- **AI/ML**: TensorFlow, Keras, Sentence Transformer, Llama-3.1-8B-Instruct (Hugging Face)
- **Embeddings**: ChromaDB, LangChain
- **Computer Vision**: OpenCV, Deepface
- **NLP**: Llama-3.1-8B-Instruct, LangChain Core
- **Database**: SQLite (development)

## 📋 Prerequisites

- Python 3.11
- Git
- pip (Python package manager)

## 🚀 Quick Start

### 1. Clone the Repository

```powershell
git clone https://github.com/<your-username>/ReviewGen.git
cd ReviewGen
```

### 2. Set Up Virtual Environment

```powershell
# Create a new virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```bash
SECRET_KEY=your-secret-key-here
DEBUG=True
GOOGLE_API_KEY=your-google-api-key-here
```

**Note**: Never commit your `.env` file! It's already in `.gitignore`.

### 5. Run Migrations

```powershell
cd cinema_review_system
python manage.py migrate
```

### 6. Create Superuser (Optional)

```powershell
python manage.py createsuperuser
```

### 7. Start Development Server

```powershell
python manage.py runserver
```

Visit `http://127.0.0.1:8000/` in your browser.

## 📁 Project Structure

```
ReviewGen/
├── cinema_review_system/          # Django project
│   ├── cinema_review_system/      # Project settings
│   │   ├── settings.py            # Django configuration
│   │   ├── urls.py                # URL routing
│   │   └── wsgi.py                # WSGI config
│   ├── emotion_app/               # Main Django app
│   │   ├── ai_components.py       # AI/ML integration
│   │   ├── models.py              # Database models
│   │   ├── views.py               # View functions
│   │   ├── templates/             # HTML templates
│   │   └── templatetags/          # Custom template filters
│   ├── manage.py                  # Django management script
│   └── send_to_chromadb.py        # ChromaDB integration
├── static/                        # Static files (CSS, JS)
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```

## 🔧 Configuration

### Django Settings

The main settings file is located at `cinema_review_system/cinema_review_system/settings.py`. For production deployment:

1. Set `DEBUG = False`
2. Update `ALLOWED_HOSTS`
3. Use environment variables for sensitive data
4. Configure a production database (PostgreSQL recommended)

### ChromaDB Setup

ChromaDB is used for semantic search. The database is created automatically when you run the application. To manually populate it:

```powershell
python cinema_review_system\send_to_chromadb.py
```

## 🧪 Testing

```powershell
cd cinema_review_system
python manage.py test
```

## 📝 Usage Examples

### Adding Reviews

1. Navigate to the home page
2. Click "Capture Emotion"
3. Click emotion and generate review
4. Perform semantic search and generate summary

### Searching Reviews

Use the semantic search feature to find reviews based on meaning, not just keywords.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## ⚠️ Important Notes

- **Database Files**: SQLite databases (`*.sqlite3`) are excluded from version control
- **Virtual Environment**: The `myvenv/` folder is ignored - create your own virtual environment
- **Media Files**: User uploads in `media/` are not tracked
- **Environment Variables**: Keep your `.env` file private and never commit it

## 🐛 Troubleshooting

### Issue: ModuleNotFoundError

**Solution**: Make sure you've activated your virtual environment and installed all dependencies:
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Issue: Database errors

**Solution**: Run migrations:
```powershell
python manage.py migrate
```

### Issue: ChromaDB errors

**Solution**: The ChromaDB folder might be missing. Check that `movie_reviews_db/` exists or recreate it using the setup scripts.

## 📧 Contact

For questions or support, please open an issue on GitHub.

## 🙏 Acknowledgments

- LangChain for AI integration framework
- Hugging Face for transformer models
- ChromaDB for vector database
- Django community for the excellent web framework