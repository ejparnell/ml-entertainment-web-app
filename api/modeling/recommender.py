"""
Recommendation system classes extracted from the modeling notebook for API use
"""

import pandas as pd
import numpy as np
import time
from typing import List, Dict, Optional
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
import re


class ContentBasedRecommender:
    """
    Content-based recommendation system using TF-IDF and cosine similarity
    """
    
    def __init__(self, max_features=10000, min_df=2, max_df=0.8, ngram_range=(1, 2)):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.content_data = None
        self.nearest_neighbors = None
        
        self.fit_time = None
        self.vectorization_time = None
        
    def preprocess_text(self, text):
        """Advanced text preprocessing for better TF-IDF results"""
        if pd.isna(text) or text == '':
            return ''
        
        text = str(text).lower()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s\-\']', ' ', text)
        text = re.sub(r'\b\d{1,3}\b', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def fit(self, content_data, text_column='content_description'):
        """Fit the recommender on content data"""
        start_time = time.time()
        
        self.content_data = content_data.copy()
        
        # Use master_text if available, otherwise content_description
        if 'master_text' in content_data.columns:
            text_column = 'master_text'
        
        # Preprocess text
        processed_texts = content_data[text_column].apply(self.preprocess_text)
        
        # Remove empty texts
        valid_mask = processed_texts.str.len() > 10
        processed_texts = processed_texts[valid_mask]
        self.content_data = self.content_data[valid_mask]
        
        # Create TF-IDF vectorizer
        vectorization_start = time.time()
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=self.ngram_range,
            stop_words='english',
            lowercase=True,
            strip_accents='ascii',
            token_pattern=r'\b[a-zA-Z][a-zA-Z0-9]{1,}\b'
        )
        
        # Fit and transform
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(processed_texts)
        self.vectorization_time = time.time() - vectorization_start
        
        # Build nearest neighbors for fast similarity search
        self.nearest_neighbors = NearestNeighbors(
            n_neighbors=min(50, len(self.content_data)),
            metric='cosine',
            algorithm='brute',
            n_jobs=-1
        )
        
        # Normalize TF-IDF matrix for cosine similarity
        tfidf_normalized = normalize(self.tfidf_matrix, norm='l2')
        self.nearest_neighbors.fit(tfidf_normalized)
        
        self.fit_time = time.time() - start_time
        
        return self
    
    def compute_similarities(self, target_idx, n_similar=20):
        """Compute similarities for a target content item using nearest neighbors"""
        if self.nearest_neighbors is None:
            raise ValueError("Recommender not fitted yet!")
        
        # Get normalized vector for target
        target_vector = normalize(self.tfidf_matrix[target_idx], norm='l2')
        
        # Find nearest neighbors
        distances, indices = self.nearest_neighbors.kneighbors(
            target_vector, 
            n_neighbors=min(n_similar + 1, len(self.content_data))
        )
        
        # Convert distances to similarities (1 - cosine_distance = cosine_similarity)
        similarities = 1 - distances[0]
        indices = indices[0]
        
        # Remove self (first result is always the item itself)
        similarities = similarities[1:]
        indices = indices[1:]
        
        return list(zip(indices, similarities))


class EnhancedRecommender:
    """
    Enhanced recommendation system addressing coverage and diversity issues
    """
    
    def __init__(self, base_recommender, content_data):
        self.base_recommender = base_recommender
        self.content_data = content_data
        self._calculate_content_metrics()
        
    def _calculate_content_metrics(self):
        """Calculate popularity scores and diversity metrics for all content"""
        
        # Popularity score based on platform distribution (inverse frequency)
        platform_counts = self.content_data['platform'].value_counts()
        self.content_data = self.content_data.copy()
        self.content_data['popularity_score'] = self.content_data['platform'].map(
            lambda x: 1.0 / platform_counts[x] if x in platform_counts else 1.0
        )
        
        # Genre diversity score
        genre_counts = {}
        for _, row in self.content_data.iterrows():
            if pd.notna(row.get('listed_in')):
                genres = [g.strip() for g in str(row['listed_in']).split(',')]
                for genre in genres:
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        def calculate_genre_diversity(listed_in):
            if pd.isna(listed_in):
                return 0.5
            genres = [g.strip() for g in str(listed_in).split(',')]
            if not genres:
                return 0.5
            scores = [1.0 / genre_counts.get(genre, 1) for genre in genres]
            return min(1.0, sum(scores) / len(scores))
        
        self.content_data['genre_diversity_score'] = self.content_data['listed_in'].apply(calculate_genre_diversity)
        
        # Temporal diversity (newer content gets slight boost for freshness)
        if 'release_year' in self.content_data.columns:
            current_year = 2024
            self.content_data['temporal_score'] = self.content_data['release_year'].apply(
                lambda year: min(1.0, (current_year - year + 1) / 20) if pd.notna(year) else 0.5
            )
        else:
            self.content_data['temporal_score'] = 0.5
    
    def enhanced_recommend_similar_content(
        self,
        title_query: str,
        platform_filter: Optional[List[str]] = None,
        content_type_filter: Optional[str] = None,
        n_recommendations: int = 10,
        diversity_weight: float = 0.3,
        coverage_boost: float = 0.2,
        min_similarity: float = 0.05
    ) -> Dict:
        """Enhanced recommendation with diversity and coverage improvements"""
        
        # Get base recommendations with expanded candidate pool
        base_result = self._recommend_similar_content(
            title_query=title_query,
            platform_filter=platform_filter,
            content_type_filter=content_type_filter,
            n_recommendations=n_recommendations * 3,
            min_similarity=min_similarity
        )
        
        if not base_result['found_match']:
            return base_result
        
        # Enhanced scoring and re-ranking
        enhanced_recommendations = []
        seen_genres = set()
        seen_platforms = set()
        platform_counts = Counter()
        genre_counts = Counter()
        
        max_per_platform = max(1, n_recommendations // 2)
        max_per_genre = max(1, n_recommendations // 3)
        
        for rec in base_result['recommendations']:
            # Find the content item in our dataset
            content_match = self.content_data[
                self.content_data['title'].str.contains(rec['title'], case=False, na=False, regex=False)
            ]
            
            if len(content_match) == 0:
                continue
                
            content_item = content_match.iloc[0]
            
            # Apply diversity constraints
            item_genres = [g.strip() for g in str(rec['genres']).split(',') if g.strip()]
            primary_genre = item_genres[0] if item_genres else 'Unknown'
            
            # Skip if we have too many from this platform or genre
            if platform_counts[rec['platform']] >= max_per_platform:
                continue
            if genre_counts.get(primary_genre, 0) >= max_per_genre:
                continue
            
            # Calculate enhanced score
            base_similarity = rec['similarity_score']
            
            # Diversity bonus
            diversity_bonus = 0
            if rec['platform'] not in seen_platforms:
                diversity_bonus += 0.1
                seen_platforms.add(rec['platform'])
            
            for genre in item_genres[:2]:
                if genre not in seen_genres:
                    diversity_bonus += 0.05
                    seen_genres.add(genre)
            
            # Coverage bonus (promote less popular content)
            popularity_score = content_item.get('popularity_score', 0.5)
            genre_diversity_score = content_item.get('genre_diversity_score', 0.5)
            coverage_bonus = (popularity_score + genre_diversity_score) / 2
            
            # Final enhanced score
            enhanced_score = (
                base_similarity * (1 - diversity_weight - coverage_boost) +
                diversity_bonus * diversity_weight +
                coverage_bonus * coverage_boost
            )
            
            rec['enhanced_score'] = enhanced_score
            rec['diversity_bonus'] = diversity_bonus
            rec['coverage_bonus'] = coverage_bonus
            
            enhanced_recommendations.append(rec)
            platform_counts[rec['platform']] += 1
            genre_counts[primary_genre] += 1
            
            if len(enhanced_recommendations) >= n_recommendations:
                break
        
        # Sort by enhanced score
        enhanced_recommendations.sort(key=lambda x: x['enhanced_score'], reverse=True)
        
        # Update the result
        enhanced_result = base_result.copy()
        enhanced_result['recommendations'] = enhanced_recommendations[:n_recommendations]
        enhanced_result['enhancement_applied'] = True
        enhanced_result['diversity_weight'] = diversity_weight
        enhanced_result['coverage_boost'] = coverage_boost
        
        return enhanced_result
    
    def _recommend_similar_content(
        self,
        title_query: str,
        platform_filter: Optional[List[str]] = None,
        content_type_filter: Optional[str] = None,
        n_recommendations: int = 10,
        min_similarity: float = 0.05
    ) -> Dict:
        """Basic recommendation function"""
        
        content_data = self.base_recommender.content_data
        
        # Find matching titles
        title_matches = content_data[
            content_data['title'].str.contains(title_query, case=False, na=False)
        ]
        
        if len(title_matches) == 0:
            return {
                'found_match': False,
                'message': f"No content found matching '{title_query}'"
            }
        
        # Use first match
        target_idx = title_matches.index[0]
        target_content = content_data.iloc[target_idx]
        
        # Get similarities
        similarities = self.base_recommender.compute_similarities(
            target_idx, 
            n_similar=n_recommendations * 3
        )
        
        # Build recommendations
        recommendations = []
        
        for idx, similarity in similarities:
            if similarity < min_similarity:
                continue
                
            candidate = content_data.iloc[idx]
            
            # Apply platform filter
            if platform_filter and candidate['platform'] not in platform_filter:
                continue
                
            # Apply content type filter
            if content_type_filter and candidate.get('type') != content_type_filter:
                continue
            
            # Add to recommendations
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
                'description': candidate.get('description', '')[:200] + '...' if len(str(candidate.get('description', ''))) > 200 else candidate.get('description', '')
            })
            
            if len(recommendations) >= n_recommendations:
                break
        
        return {
            'found_match': True,
            'recommendations': recommendations,
            'target_content': {
                'title': target_content['title'],
                'platform': target_content['platform'],
                'type': target_content.get('type', 'Unknown')
            }
        }