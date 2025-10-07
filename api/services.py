import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
import logging
from datetime import datetime
import sys
import os
from collections import Counter

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from schemas import ContentItem, Platform, ContentType

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelLoader:
    """Load and initialize the recommendation system"""
    
    def __init__(self, model_path: str = None, data_path: str = None):
        self.model_path = model_path or "../processed_data"
        self.data_path = data_path or "../processed_data"
        self.recommender = None
        self.enhanced_recommender = None
        self.content_data = None
        self.is_loaded = False
        
    def load_model(self) -> bool:
        """Load the trained recommendation model and data"""
        try:
            logger.info("Loading recommendation model and data...")
            
            # Load the content data
            data_file = Path(self.data_path) / "unified_content_dataset.csv"
            if not data_file.exists():
                logger.error(f"Data file not found: {data_file}")
                return False
                
            self.content_data = pd.read_csv(data_file)
            logger.info(f"Loaded {len(self.content_data)} content items")
            
            # Initialize recommender (since we don't have saved models, we'll recreate)
            from modeling.recommender import ContentBasedRecommender, EnhancedRecommender
            
            # Create and train the base recommender
            self.recommender = ContentBasedRecommender(
                max_features=15000,
                min_df=2,
                max_df=0.85,
                ngram_range=(1, 2)
            )
            
            # Train the model
            self.recommender.fit(self.content_data)
            
            # Create enhanced recommender
            self.enhanced_recommender = EnhancedRecommender(
                self.recommender, 
                self.content_data
            )
            
            self.is_loaded = True
            logger.info("Model loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {"loaded": False}
            
        return {
            "loaded": True,
            "content_items": len(self.content_data) if self.content_data is not None else 0,
            "platforms": self.content_data['platform'].nunique() if self.content_data is not None else 0,
            "model_type": "Enhanced Content-Based Filtering",
            "last_loaded": datetime.utcnow().isoformat()
        }


class RecommendationService:
    """Service class for generating recommendations"""
    
    def __init__(self, model_loader: ModelLoader):
        self.model_loader = model_loader
        
    def get_top_shows(
        self,
        n_shows: int = 20,
        platform_filter: Optional[List[str]] = None,
        content_type_filter: Optional[str] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None
    ) -> List[ContentItem]:
        """Get top shows based on filters"""
        
        if not self.model_loader.is_loaded:
            raise ValueError("Model not loaded")
        
        content_data = self.model_loader.content_data.copy()
        
        # Apply filters
        if platform_filter and Platform.all.value not in platform_filter:
            platform_filter = [p.replace("_", " ").title() if "_" in p else p for p in platform_filter]
            content_data = content_data[content_data['platform'].isin(platform_filter)]
            
        if content_type_filter and content_type_filter != ContentType.all.value:
            content_data = content_data[content_data['type'] == content_type_filter]
            
        if min_year:
            content_data = content_data[
                (content_data['release_year'].notna()) & 
                (content_data['release_year'] >= min_year)
            ]
            
        if max_year:
            content_data = content_data[
                (content_data['release_year'].notna()) & 
                (content_data['release_year'] <= max_year)
            ]
        
        # Sort by a combination of factors (release year, content richness if available)
        if 'content_richness_score' in content_data.columns:
            # Sort by content richness and recent years
            content_data['composite_score'] = (
                content_data['content_richness_score'].fillna(0.5) * 0.7 +
                (content_data['release_year'].fillna(2000) / 2030) * 0.3
            )
            top_content = content_data.nlargest(n_shows, 'composite_score')
        else:
            # Fallback to release year and random sampling
            recent_content = content_data[content_data['release_year'].notna()]
            if len(recent_content) > n_shows:
                top_content = recent_content.nlargest(n_shows, 'release_year')
            else:
                top_content = content_data.sample(min(n_shows, len(content_data)))
        
        # Convert to ContentItem objects
        result = []
        for _, row in top_content.iterrows():
            result.append(ContentItem(
                title=row['title'],
                platform=row.get('platform'),
                type=row.get('type'),
                release_year=int(row['release_year']) if pd.notna(row.get('release_year')) else None,
                rating=row.get('rating'),
                genres=row.get('listed_in'),
                cast=row.get('cast'),
                director=row.get('director'),
                description=self._truncate_description(row.get('description', ''))
            ))
        
        return result
    
    def get_recommendations_for_titles(
        self,
        titles: List[str],
        n_recommendations: int = 10,
        platform_filter: Optional[List[str]] = None,
        content_type_filter: Optional[str] = None,
        min_similarity: float = 0.05,
        diversity_weight: float = 0.3,
        coverage_boost: float = 0.2
    ) -> Tuple[List[ContentItem], Dict[str, Any]]:
        """Get recommendations based on input titles"""
        
        if not self.model_loader.is_loaded:
            raise ValueError("Model not loaded")
        
        # Process platform filter
        processed_platform_filter = None
        if platform_filter and Platform.all.value not in platform_filter:
            processed_platform_filter = [
                p.replace("_", " ").title() if "_" in p else p 
                for p in platform_filter
            ]
        
        # Process content type filter
        processed_content_type = None
        if content_type_filter and content_type_filter != ContentType.all.value:
            processed_content_type = content_type_filter
        
        all_recommendations = []
        successful_queries = []
        failed_queries = []
        
        # Get recommendations for each title
        for title in titles:
            try:
                # Use enhanced recommender if available
                if hasattr(self.model_loader.enhanced_recommender, 'enhanced_recommend_similar_content'):
                    result = self.model_loader.enhanced_recommender.enhanced_recommend_similar_content(
                        title_query=title,
                        platform_filter=processed_platform_filter,
                        content_type_filter=processed_content_type,
                        n_recommendations=n_recommendations,
                        diversity_weight=diversity_weight,
                        coverage_boost=coverage_boost,
                        min_similarity=min_similarity
                    )
                else:
                    # Fallback to basic recommender
                    result = self._basic_recommend_similar_content(
                        title,
                        processed_platform_filter,
                        processed_content_type,
                        n_recommendations,
                        min_similarity
                    )
                
                if result.get('found_match') and result.get('recommendations'):
                    successful_queries.append(title)
                    for rec in result['recommendations']:
                        all_recommendations.append(ContentItem(
                            title=rec['title'],
                            platform=rec.get('platform'),
                            type=rec.get('type'),
                            release_year=int(rec['release_year']) if rec.get('release_year') != 'Unknown' else None,
                            rating=rec.get('rating'),
                            genres=rec.get('genres'),
                            cast=rec.get('cast'),
                            director=rec.get('director'),
                            description=self._truncate_description(rec.get('description', '')),
                            similarity_score=rec.get('similarity_score') or rec.get('enhanced_score')
                        ))
                else:
                    failed_queries.append(title)
                    
            except Exception as e:
                logger.error(f"Error getting recommendations for '{title}': {str(e)}")
                failed_queries.append(title)
        
        # Remove duplicates and apply diversity
        final_recommendations = self._apply_diversity_constraints(
            all_recommendations, 
            n_recommendations
        )
        
        # Generate metadata
        metadata = {
            "successful_queries": successful_queries,
            "failed_queries": failed_queries,
            "total_candidates": len(all_recommendations),
            "algorithm": "enhanced_content_based" if self.model_loader.enhanced_recommender else "basic_content_based",
            "diversity_applied": True
        }
        
        return final_recommendations, metadata
    
    def _basic_recommend_similar_content(
        self, 
        title: str, 
        platform_filter: Optional[List[str]], 
        content_type_filter: Optional[str],
        n_recommendations: int,
        min_similarity: float
    ) -> Dict:
        """Basic recommendation fallback"""
        
        content_data = self.model_loader.content_data
        
        # Find matching titles
        title_matches = content_data[
            content_data['title'].str.contains(title, case=False, na=False)
        ]
        
        if len(title_matches) == 0:
            return {'found_match': False, 'message': f"No content found matching '{title}'"}
        
        # Use first match
        target_idx = title_matches.index[0]
        target_content = content_data.iloc[target_idx]
        
        # Get similarities using the base recommender
        try:
            similarities = self.model_loader.recommender.compute_similarities(
                target_idx, n_similar=n_recommendations * 2
            )
        except:
            # Fallback to genre-based recommendations
            return self._genre_based_recommendations(target_content, n_recommendations)
        
        # Build recommendations
        recommendations = []
        for idx, similarity in similarities:
            if similarity < min_similarity:
                continue
                
            candidate = content_data.iloc[idx]
            
            # Apply filters
            if platform_filter and candidate['platform'] not in platform_filter:
                continue
            if content_type_filter and candidate.get('type') != content_type_filter:
                continue
            
            recommendations.append({
                'title': candidate['title'],
                'platform': candidate['platform'],
                'type': candidate.get('type', 'Unknown'),
                'release_year': candidate.get('release_year', 'Unknown'),
                'rating': candidate.get('rating', 'Unknown'),
                'similarity_score': float(similarity),
                'genres': candidate.get('listed_in', 'Unknown'),
                'cast': candidate.get('cast', 'Unknown'),
                'director': candidate.get('director', 'Unknown'),
                'description': candidate.get('description', '')
            })
            
            if len(recommendations) >= n_recommendations:
                break
        
        return {
            'found_match': True,
            'recommendations': recommendations,
            'target_content': {
                'title': target_content['title'],
                'platform': target_content['platform']
            }
        }
    
    def _genre_based_recommendations(self, target_content: pd.Series, n_recommendations: int) -> Dict:
        """Fallback genre-based recommendations"""
        
        if pd.isna(target_content.get('listed_in')):
            return {'found_match': False, 'message': 'No genre information available'}
        
        target_genres = set(g.strip().lower() for g in str(target_content['listed_in']).split(','))
        content_data = self.model_loader.content_data
        
        # Score content by genre overlap
        scores = []
        for idx, row in content_data.iterrows():
            if idx == target_content.name:  # Skip self
                continue
                
            if pd.isna(row.get('listed_in')):
                continue
                
            content_genres = set(g.strip().lower() for g in str(row['listed_in']).split(','))
            overlap = len(target_genres.intersection(content_genres))
            
            if overlap > 0:
                scores.append((idx, overlap / len(target_genres.union(content_genres))))
        
        # Sort by score and take top recommendations
        scores.sort(key=lambda x: x[1], reverse=True)
        recommendations = []
        
        for idx, score in scores[:n_recommendations]:
            candidate = content_data.iloc[idx]
            recommendations.append({
                'title': candidate['title'],
                'platform': candidate['platform'],
                'type': candidate.get('type', 'Unknown'),
                'release_year': candidate.get('release_year', 'Unknown'),
                'rating': candidate.get('rating', 'Unknown'),
                'similarity_score': float(score),
                'genres': candidate.get('listed_in', 'Unknown'),
                'cast': candidate.get('cast', 'Unknown'),
                'director': candidate.get('director', 'Unknown'),
                'description': candidate.get('description', '')
            })
        
        return {
            'found_match': True,
            'recommendations': recommendations,
            'target_content': {
                'title': target_content['title'],
                'platform': target_content['platform']
            }
        }
    
    def _apply_diversity_constraints(self, recommendations: List[ContentItem], n_final: int) -> List[ContentItem]:
        """Apply diversity constraints to recommendations"""
        
        if len(recommendations) <= n_final:
            return recommendations
        
        # Remove exact duplicates
        seen_titles = set()
        unique_recs = []
        for rec in recommendations:
            title_key = rec.title.lower()
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                unique_recs.append(rec)
        
        if len(unique_recs) <= n_final:
            return unique_recs
        
        # Apply platform diversity
        final_recs = []
        platform_counts = Counter()
        max_per_platform = max(1, n_final // 2)  # Max 50% from one platform
        
        # Sort by similarity score (if available)
        unique_recs.sort(key=lambda x: x.similarity_score or 0, reverse=True)
        
        for rec in unique_recs:
            if len(final_recs) >= n_final:
                break
                
            platform = rec.platform or "Unknown"
            if platform_counts[platform] < max_per_platform:
                final_recs.append(rec)
                platform_counts[platform] += 1
        
        return final_recs[:n_final]
    
    def _truncate_description(self, description: str, max_length: int = 200) -> str:
        """Truncate description to max length"""
        if not description or pd.isna(description):
            return ""
        
        desc_str = str(description)
        if len(desc_str) <= max_length:
            return desc_str
        
        return desc_str[:max_length].rsplit(' ', 1)[0] + "..."


# Global instances
model_loader = ModelLoader()
recommendation_service = RecommendationService(model_loader)