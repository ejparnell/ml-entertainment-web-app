from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class HealthStatus(str, Enum):
    """API Health Status"""
    healthy = "healthy"
    unhealthy = "unhealthy"
    loading = "loading"


class ContentType(str, Enum):
    """Content Type Enum"""
    movie = "Movie"
    tv_show = "TV Show"
    all = "All"


class Platform(str, Enum):
    """Streaming Platform Enum"""
    netflix = "Netflix"
    hulu = "Hulu"
    amazon_prime = "Amazon Prime"
    disney_plus = "Disney+"
    all = "All"


class HealthResponse(BaseModel):
    """Health check response model"""
    status: HealthStatus
    message: str
    model_loaded: bool
    api_version: str = "1.0.0"
    timestamp: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "message": "Recommendation API is ready",
                "model_loaded": True,
                "api_version": "1.0.0",
                "timestamp": "2025-10-07T10:30:00Z"
            }
        }


class ContentItem(BaseModel):
    """Individual content item model"""
    title: str = Field(..., description="Title of the content")
    platform: Optional[str] = Field(None, description="Streaming platform")
    type: Optional[ContentType] = Field(None, description="Content type (Movie/TV Show)")
    release_year: Optional[int] = Field(None, description="Release year")
    rating: Optional[str] = Field(None, description="Content rating")
    genres: Optional[str] = Field(None, description="Comma-separated genres")
    cast: Optional[str] = Field(None, description="Main cast members")
    director: Optional[str] = Field(None, description="Director(s)")
    description: Optional[str] = Field(None, description="Content description")
    similarity_score: Optional[float] = Field(None, description="Similarity score (for recommendations)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "title": "Breaking Bad",
                "platform": "Netflix",
                "type": "TV Show",
                "release_year": 2008,
                "rating": "TV-MA",
                "genres": "Crime, Drama, Thriller",
                "cast": "Bryan Cranston, Aaron Paul, Anna Gunn",
                "director": "Vince Gilligan",
                "description": "A high school chemistry teacher turned methamphetamine manufacturer...",
                "similarity_score": 0.95
            }
        }


class RecommendationRequest(BaseModel):
    """Request model for POST recommendations"""
    titles: List[str] = Field(..., min_items=1, max_items=10, description="List of titles to base recommendations on")
    n_recommendations: Optional[int] = Field(10, ge=1, le=50, description="Number of recommendations to return")
    platform_filter: Optional[List[Platform]] = Field(None, description="Filter by streaming platforms")
    content_type_filter: Optional[ContentType] = Field(None, description="Filter by content type")
    min_similarity: Optional[float] = Field(0.05, ge=0.0, le=1.0, description="Minimum similarity threshold")
    diversity_weight: Optional[float] = Field(0.3, ge=0.0, le=1.0, description="Weight for diversity boosting")
    coverage_boost: Optional[float] = Field(0.2, ge=0.0, le=1.0, description="Weight for coverage enhancement")
    
    class Config:
        json_schema_extra = {
            "example": {
                "titles": ["Breaking Bad", "Friends"],
                "n_recommendations": 10,
                "platform_filter": ["Netflix", "Hulu"],
                "content_type_filter": "All",
                "min_similarity": 0.05,
                "diversity_weight": 0.3,
                "coverage_boost": 0.2
            }
        }


class TopShowsRequest(BaseModel):
    """Request model for GET top shows"""
    n_shows: Optional[int] = Field(20, ge=1, le=100, description="Number of top shows to return")
    platform_filter: Optional[List[Platform]] = Field(None, description="Filter by streaming platforms")
    content_type_filter: Optional[ContentType] = Field(None, description="Filter by content type")
    min_year: Optional[int] = Field(None, ge=1900, le=2030, description="Minimum release year")
    max_year: Optional[int] = Field(None, ge=1900, le=2030, description="Maximum release year")
    
    class Config:
        json_schema_extra = {
            "example": {
                "n_shows": 20,
                "platform_filter": ["Netflix"],
                "content_type_filter": "Movie",
                "min_year": 2020,
                "max_year": 2024
            }
        }


class RecommendationResponse(BaseModel):
    """Response model for recommendations"""
    success: bool
    message: str
    recommendations: List[ContentItem]
    query_info: Dict[str, Any]
    metadata: Dict[str, Any]
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Recommendations generated successfully",
                "recommendations": [
                    {
                        "title": "Better Call Saul",
                        "platform": "Netflix",
                        "type": "TV Show",
                        "release_year": 2015,
                        "rating": "TV-MA",
                        "genres": "Crime, Drama",
                        "similarity_score": 0.87
                    }
                ],
                "query_info": {
                    "input_titles": ["Breaking Bad"],
                    "filters_applied": {
                        "platforms": ["Netflix"],
                        "content_type": "All"
                    }
                },
                "metadata": {
                    "processing_time_ms": 25.3,
                    "total_candidates": 150,
                    "algorithm": "enhanced_content_based"
                }
            }
        }


class ErrorResponse(BaseModel):
    """Error response model"""
    success: bool = False
    error: str
    error_code: str
    details: Optional[Dict[str, Any]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": False,
                "error": "Invalid title provided",
                "error_code": "INVALID_INPUT",
                "details": {
                    "invalid_titles": ["NonexistentShow123"]
                }
            }
        }