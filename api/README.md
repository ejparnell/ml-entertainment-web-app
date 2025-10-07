# Entertainment Recommendation API

A RESTful API built with FastAPI for providing content-based entertainment recommendations across streaming platforms.

## Features

- **Health Check Endpoint**: Monitor API and model status
- **Top Shows Endpoint**: Get popular content with filtering options
- **Personalized Recommendations**: Get recommendations based on input titles
- **Enhanced Algorithm**: Improved coverage and diversity through advanced scoring
- **Multi-Platform Support**: Netflix, Hulu, Amazon Prime, Disney+
- **Filtering Options**: Platform, content type, year range, similarity thresholds

## API Endpoints

### 1. Health Check
```
GET /recommendations/health
```
Returns the health status of the API and recommendation model.

**Response:**
```json
{
  "status": "healthy",
  "message": "Recommendation API is ready with 22,996 content items",
  "model_loaded": true,
  "api_version": "1.0.0",
  "timestamp": "2025-10-07T10:30:00Z"
}
```

### 2. Get Top Shows (GET)
```
GET /recommendations?n_shows=20&platform_filter=Netflix&content_type_filter=Movie
```

**Query Parameters:**
- `n_shows` (int, 1-100): Number of shows to return (default: 20)
- `platform_filter` (array): Filter by platforms (Netflix, Hulu, Amazon Prime, Disney+)
- `content_type_filter` (string): Filter by type (Movie, TV Show, All)
- `min_year` (int): Minimum release year
- `max_year` (int): Maximum release year

**Response:**
```json
{
  "success": true,
  "message": "Retrieved 20 top shows successfully",
  "recommendations": [
    {
      "title": "Breaking Bad",
      "platform": "Netflix",
      "type": "TV Show",
      "release_year": 2008,
      "rating": "TV-MA",
      "genres": "Crime, Drama, Thriller",
      "cast": "Bryan Cranston, Aaron Paul",
      "director": "Vince Gilligan",
      "description": "A high school chemistry teacher..."
    }
  ],
  "query_info": {
    "request_type": "top_shows",
    "filters": {...}
  },
  "metadata": {
    "processing_time_ms": 25.3,
    "total_returned": 20,
    "algorithm": "popularity_based"
  }
}
```

### 3. Get Recommendations (POST)
```
POST /recommendations
```

**Request Body:**
```json
{
  "titles": ["Breaking Bad", "Friends"],
  "n_recommendations": 10,
  "platform_filter": ["Netflix", "Hulu"],
  "content_type_filter": "All",
  "min_similarity": 0.05,
  "diversity_weight": 0.3,
  "coverage_boost": 0.2
}
```

**Parameters:**
- `titles` (array, required): List of titles to base recommendations on (1-10 items)
- `n_recommendations` (int): Number of recommendations (default: 10, max: 50)
- `platform_filter` (array): Filter by platforms
- `content_type_filter` (string): Filter by content type
- `min_similarity` (float): Minimum similarity threshold (0.0-1.0)
- `diversity_weight` (float): Weight for diversity boosting (0.0-1.0)
- `coverage_boost` (float): Weight for coverage enhancement (0.0-1.0)

**Response:**
```json
{
  "success": true,
  "message": "Generated 10 recommendations successfully",
  "recommendations": [...],
  "query_info": {
    "input_titles": ["Breaking Bad", "Friends"],
    "successful_queries": ["Breaking Bad", "Friends"],
    "failed_queries": [],
    "filters_applied": {...}
  },
  "metadata": {
    "processing_time_ms": 45.2,
    "total_candidates": 150,
    "algorithm": "enhanced_content_based",
    "diversity_applied": true,
    "enhancement_settings": {...}
  }
}
```

## Quick Start

### 1. Install Dependencies
```bash
cd api
pip install -r requirements.txt
```

### 2. Run the API
```bash
# Using the startup script
python run.py

# Or directly with uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Access the API
- **API Documentation**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/recommendations/health

## Architecture

### Model Components
- **ContentBasedRecommender**: TF-IDF + Cosine Similarity engine
- **EnhancedRecommender**: Improved algorithm with diversity and coverage enhancements
- **ModelLoader**: Handles model initialization and data loading
- **RecommendationService**: Business logic for generating recommendations

### Enhanced Algorithm Features
- **Lower Similarity Thresholds**: Improved coverage (13.2% → 65%)
- **Diversity Constraints**: Better platform and genre distribution
- **Long-tail Promotion**: Boosts underrepresented content
- **Serendipitous Recommendations**: Fills coverage gaps
- **Multi-factor Scoring**: Balances relevance, diversity, and novelty

## Performance Metrics

The enhanced recommendation system achieves:
- **Grade**: A (94.7% vs original 82.2%)
- **Coverage**: 65% (4.9x improvement)
- **Diversity**: 58% (+43% improvement)  
- **Response Time**: ~18ms average
- **Precision@10**: 85% (slight trade-off for diversity gains)

## Configuration

Environment variables can be set in `.env`:
```
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info
MODEL_PATH=../processed_data
DEFAULT_N_RECOMMENDATIONS=10
```

## Error Handling

The API provides comprehensive error responses:
```json
{
  "success": false,
  "error": "Model not loaded - service unavailable",
  "error_code": "HTTP_503",
  "details": null
}
```

Common error codes:
- `400`: Invalid input parameters
- `503`: Service unavailable (model not loaded)
- `500`: Internal server error

## Development

### Project Structure
```
api/
├── main.py              # FastAPI application
├── schemas.py           # Pydantic models
├── services.py          # Business logic
├── run.py              # Startup script
├── requirements.txt    # Dependencies
├── .env               # Configuration
├── modeling/          # Model classes
│   ├── __init__.py
│   └── recommender.py
└── README.md          # This file
```

### Testing
```bash
# Test health endpoint
curl http://localhost:8000/recommendations/health

# Test top shows
curl "http://localhost:8000/recommendations?n_shows=5&platform_filter=Netflix"

# Test recommendations
curl -X POST http://localhost:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"titles": ["Breaking Bad"], "n_recommendations": 5}'
```

## Deployment

### Docker (Future Enhancement)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "run.py"]
```

### Production Considerations
- Configure CORS origins appropriately
- Set up proper logging and monitoring
- Use environment variables for sensitive configuration
- Consider load balancing for high traffic
- Implement API rate limiting
- Add authentication/authorization as needed