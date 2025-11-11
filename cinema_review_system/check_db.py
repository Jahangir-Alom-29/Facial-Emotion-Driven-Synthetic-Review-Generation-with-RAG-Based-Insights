import os
import sys
import django

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'cinema_review_system.settings')
django.setup()

from emotion_app.models import MovieReview
import chromadb

print("=" * 50)
print("DATABASE STATUS CHECK")
print("=" * 50)

# Check Django DB
django_count = MovieReview.objects.count()
print(f"\n✓ Django DB - Total reviews: {django_count}")

if django_count > 0:
    print("\nSample reviews in Django DB:")
    for review in MovieReview.objects.all()[:5]:
        print(f"  - {review.movie_id}: {review.emotion} - {review.review_text[:50]}...")
else:
    print("  → No reviews in Django database")

# Check ChromaDB
print("\n" + "=" * 50)
try:
    chroma_client = chromadb.PersistentClient(path="./movie_reviews_db")
    collection = chroma_client.get_or_create_collection(name="movie_reviews")
    chroma_count = collection.count()
    print(f"✓ ChromaDB - Total reviews: {chroma_count}")
    
    if chroma_count > 0:
        # Get some sample data
        results = collection.get(limit=5)
        print("\nSample reviews in ChromaDB:")
        for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
            print(f"  - {metadata.get('movie_id', 'N/A')}: {metadata.get('emotion', 'N/A')} - {doc[:50]}...")
    else:
        print("  → No reviews in ChromaDB")
except Exception as e:
    print(f"✗ ChromaDB Error: {e}")

print("\n" + "=" * 50)
