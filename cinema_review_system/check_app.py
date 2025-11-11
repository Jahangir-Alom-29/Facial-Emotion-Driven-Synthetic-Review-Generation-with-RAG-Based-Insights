import os
import sys
import django

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'cinema_review_system.settings')
django.setup()

from emotion_app.ai_components import AIComponents

print("=" * 60)
print("TESTING QUERY FUNCTIONALITY")
print("=" * 60)

ai = AIComponents()

# Test 1: Query all reviews
print("\n1. Testing general query...")
results = ai.query_reviews("movie review", None)
if results['success']:
    print(f"   ✓ Found {results['count']} reviews")
else:
    print(f"   ✗ Error: {results.get('error', 'Unknown')}")

# Test 2: Query for specific movie
print("\n2. Testing movie-specific query (MOVIE_001)...")
results = ai.query_reviews("review", "MOVIE_001")
if results['success']:
    print(f"   ✓ Found {results['count']} reviews for MOVIE_001")
    if results['count'] > 0:
        print(f"   Sample: {results['results']['documents'][0][0][:80]}...")
else:
    print(f"   ✗ Error: {results.get('error', 'Unknown')}")

# Test 3: Query for emotions
print("\n3. Testing emotion-based query...")
results = ai.query_reviews("happy positive", None)
if results['success']:
    print(f"   ✓ Found {results['count']} reviews matching 'happy positive'")
else:
    print(f"   ✗ Error: {results.get('error', 'Unknown')}")

# Test 4: Movie summary
print("\n4. Testing movie summary (MOVIE_002)...")
summary = ai.generate_movie_summary("MOVIE_002")
if summary['success']:
    print(f"   ✓ Generated summary for MOVIE_002")
    print(f"   - Total reviews: {summary['total_reviews']}")
    print(f"   - Emotion distribution: {summary['emotion_distribution']}")
    print(f"   - Sentiment: {summary['sentiment_category']} ({summary['avg_sentiment']:.2f})")
else:
    print(f"   ✗ Error: {summary.get('error', 'Unknown')}")

print("\n" + "=" * 60)
print("ALL TESTS COMPLETE")
print("=" * 60)
