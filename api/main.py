"""
FastAPI application for the Entertainment Recommendation System
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime
import logging
import time
from typing import List, Optional

from schemas import (
    HealthResponse, HealthStatus, RecommendationResponse, ErrorResponse,
    RecommendationRequest, TopShowsRequest, ContentItem, Platform, ContentType
)
from services import model_loader, recommendation_service

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Entertainment Recommendation API",
    description="A RESTful API for content-based entertainment recommendations across streaming platforms",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load the recommendation model on startup"""
    logger.info("Starting up Entertainment Recommendation API...")
    
    # Load model in background
    success = model_loader.load_model()
    if success:
        logger.info("Model loaded successfully!")
    else:
        logger.error("Failed to load model - API will be in unhealthy state")


@app.get(
    "/recommendations/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check the health status of the recommendation API and model"
)
async def health_check() -> HealthResponse:
    """
    Check the health of the recommendation API
    
    Returns:
        HealthResponse: Current health status of the API and model
    """
    try:
        model_info = model_loader.get_model_info()
        
        if model_info.get("loaded", False):
            status = HealthStatus.healthy
            message = f"Recommendation API is ready with {model_info.get('content_items', 0)} content items"
        else:
            status = HealthStatus.unhealthy
            message = "Model is not loaded - API is not ready"
        
        return HealthResponse(
            status=status,
            message=message,
            model_loaded=model_info.get("loaded", False),
            timestamp=datetime.utcnow().isoformat() + "Z"
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status=HealthStatus.unhealthy,
            message=f"Health check failed: {str(e)}",
            model_loaded=False,
            timestamp=datetime.utcnow().isoformat() + "Z"
        )


@app.get(
    "/recommendations",
    response_model=RecommendationResponse,
    summary="Get Top Shows",
    description="Get a list of top shows/movies based on filters"
)
async def get_top_shows(
    n_shows: int = Query(20, ge=1, le=100, description="Number of shows to return"),
    platform_filter: Optional[List[Platform]] = Query(None, description="Filter by platforms"),
    content_type_filter: Optional[ContentType] = Query(None, description="Filter by content type"),
    min_year: Optional[int] = Query(None, ge=1900, le=2030, description="Minimum release year"),
    max_year: Optional[int] = Query(None, ge=1900, le=2030, description="Maximum release year")
) -> RecommendationResponse:
    """
    Get top shows based on various filters
    
    Args:
        n_shows: Number of shows to return (1-100)
        platform_filter: List of platforms to include
        content_type_filter: Type of content (Movie/TV Show/All)
        min_year: Minimum release year
        max_year: Maximum release year
        
    Returns:
        RecommendationResponse: List of top shows matching filters
    """
    start_time = time.time()
    
    try:
        if not model_loader.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded - service unavailable"
            )
        
        # Convert enum values to strings
        platform_list = [p.value for p in platform_filter] if platform_filter else None
        content_type = content_type_filter.value if content_type_filter else None
        
        # Get top shows
        top_shows = recommendation_service.get_top_shows(
            n_shows=n_shows,
            platform_filter=platform_list,
            content_type_filter=content_type,
            min_year=min_year,
            max_year=max_year
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return RecommendationResponse(
            success=True,
            message=f"Retrieved {len(top_shows)} top shows successfully",
            recommendations=top_shows,
            query_info={
                "request_type": "top_shows",
                "filters": {
                    "n_shows": n_shows,
                    "platforms": platform_list,
                    "content_type": content_type,
                    "year_range": f"{min_year or 'Any'} - {max_year or 'Any'}"
                }
            },
            metadata={
                "processing_time_ms": round(processing_time, 2),
                "total_returned": len(top_shows),
                "algorithm": "popularity_based"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting top shows: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.post(
    "/recommendations",
    response_model=RecommendationResponse,
    summary="Get Recommendations",
    description="Get personalized recommendations based on input titles"
)
async def get_recommendations(request: RecommendationRequest) -> RecommendationResponse:
    """
    Get personalized recommendations based on input titles
    
    Args:
        request: RecommendationRequest containing titles and preferences
        
    Returns:
        RecommendationResponse: Personalized recommendations
    """
    start_time = time.time()
    
    try:
        if not model_loader.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded - service unavailable"
            )
        
        # Validate input
        if not request.titles or len(request.titles) == 0:
            raise HTTPException(
                status_code=400,
                detail="At least one title must be provided"
            )
        
        # Convert enum values to strings
        platform_list = [p.value for p in request.platform_filter] if request.platform_filter else None
        content_type = request.content_type_filter.value if request.content_type_filter else None
        
        # Get recommendations
        recommendations, metadata = recommendation_service.get_recommendations_for_titles(
            titles=request.titles,
            n_recommendations=request.n_recommendations,
            platform_filter=platform_list,
            content_type_filter=content_type,
            min_similarity=request.min_similarity,
            diversity_weight=request.diversity_weight,
            coverage_boost=request.coverage_boost
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        # Check if we found any recommendations
        if len(recommendations) == 0:
            return RecommendationResponse(
                success=False,
                message="No recommendations found for the provided titles",
                recommendations=[],
                query_info={
                    "input_titles": request.titles,
                    "successful_queries": metadata.get("successful_queries", []),
                    "failed_queries": metadata.get("failed_queries", [])
                },
                metadata={
                    "processing_time_ms": round(processing_time, 2),
                    "algorithm": metadata.get("algorithm", "unknown")
                }
            )
        
        return RecommendationResponse(
            success=True,
            message=f"Generated {len(recommendations)} recommendations successfully",
            recommendations=recommendations,
            query_info={
                "input_titles": request.titles,
                "successful_queries": metadata.get("successful_queries", []),
                "failed_queries": metadata.get("failed_queries", []),
                "filters_applied": {
                    "platforms": platform_list,
                    "content_type": content_type,
                    "min_similarity": request.min_similarity
                }
            },
            metadata={
                "processing_time_ms": round(processing_time, 2),
                "total_candidates": metadata.get("total_candidates", 0),
                "algorithm": metadata.get("algorithm", "content_based"),
                "diversity_applied": metadata.get("diversity_applied", False),
                "enhancement_settings": {
                    "diversity_weight": request.diversity_weight,
                    "coverage_boost": request.coverage_boost
                }
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_code=f"HTTP_{exc.status_code}"
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            error_code="INTERNAL_ERROR",
            details={"message": str(exc)}
        ).dict()
    )


# Additional utility endpoints
@app.get("/recommendations/info")
async def get_api_info():
    """Get API information and model details"""
    model_info = model_loader.get_model_info()
    
    return {
        "api": {
            "name": "Entertainment Recommendation API",
            "version": "1.0.0",
            "description": "Content-based recommendation system for streaming platforms"
        },
        "model": model_info,
        "endpoints": [
            "/recommendations/health - Health check",
            "/recommendations (GET) - Get top shows",
            "/recommendations (POST) - Get personalized recommendations",
            "/recommendations/info - This endpoint"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)