"""
Simple test script for the Entertainment Recommendation API
Run this after starting the API to verify it's working correctly
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    print("🔍 Testing Health Check Endpoint...")
    
    try:
        response = requests.get(f"{BASE_URL}/recommendations/health")
        print(f"   Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Status: {data['status']}")
            print(f"   Model Loaded: {data['model_loaded']}")
            print(f"   Message: {data['message']}")
            return True
        else:
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"   Error: {str(e)}")
        return False

def test_top_shows():
    """Test the GET recommendations endpoint"""
    print("\n🎬 Testing Top Shows Endpoint...")
    
    try:
        params = {
            "n_shows": 5,
            "platform_filter": ["Netflix"],
            "content_type_filter": "Movie"
        }
        
        response = requests.get(f"{BASE_URL}/recommendations", params=params)
        print(f"   Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Success: {data['success']}")
            print(f"   Found {len(data['recommendations'])} shows")
            
            if data['recommendations']:
                print("   Sample recommendation:")
                rec = data['recommendations'][0]
                print(f"     • {rec['title']} ({rec['platform']}) - {rec['type']}")
            
            return True
        else:
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"   Error: {str(e)}")
        return False

def test_personalized_recommendations():
    """Test the POST recommendations endpoint"""
    print("\n🎯 Testing Personalized Recommendations Endpoint...")
    
    try:
        payload = {
            "titles": ["Breaking Bad", "Friends"],
            "n_recommendations": 5,
            "platform_filter": ["Netflix", "Hulu"],
            "diversity_weight": 0.3,
            "coverage_boost": 0.2
        }
        
        response = requests.post(
            f"{BASE_URL}/recommendations",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"   Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Success: {data['success']}")
            print(f"   Found {len(data['recommendations'])} recommendations")
            
            query_info = data.get('query_info', {})
            print(f"   Successful queries: {query_info.get('successful_queries', [])}")
            print(f"   Failed queries: {query_info.get('failed_queries', [])}")
            
            metadata = data.get('metadata', {})
            print(f"   Processing time: {metadata.get('processing_time_ms', 0):.1f}ms")
            print(f"   Algorithm: {metadata.get('algorithm', 'unknown')}")
            
            if data['recommendations']:
                print("   Top 3 recommendations:")
                for i, rec in enumerate(data['recommendations'][:3], 1):
                    score = rec.get('similarity_score', 0)
                    print(f"     {i}. {rec['title']} ({rec['platform']}) - Score: {score:.3f}")
            
            return True
        else:
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"   Error: {str(e)}")
        return False

def test_api_info():
    """Test the API info endpoint"""
    print("\n📋 Testing API Info Endpoint...")
    
    try:
        response = requests.get(f"{BASE_URL}/recommendations/info")
        print(f"   Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"   API Name: {data['api']['name']}")
            print(f"   Version: {data['api']['version']}")
            print(f"   Model Loaded: {data['model'].get('loaded', False)}")
            
            if data['model'].get('loaded'):
                print(f"   Content Items: {data['model'].get('content_items', 0):,}")
                print(f"   Platforms: {data['model'].get('platforms', 0)}")
            
            return True
        else:
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"   Error: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("🧪 ENTERTAINMENT RECOMMENDATION API TEST SUITE")
    print("=" * 60)
    
    # Check if API is running
    try:
        requests.get(BASE_URL, timeout=5)
    except:
        print("❌ API is not running. Please start the API first:")
        print("   cd api && python run.py")
        return
    
    tests = [
        test_health_check,
        test_api_info,
        test_top_shows,
        test_personalized_recommendations
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
                print("   ✅ PASSED")
            else:
                print("   ❌ FAILED")
        except Exception as e:
            print(f"   ❌ ERROR: {str(e)}")
    
    print(f"\n📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! API is working correctly.")
    else:
        print(f"⚠️ {total - passed} test(s) failed. Check the API logs for details.")

if __name__ == "__main__":
    main()