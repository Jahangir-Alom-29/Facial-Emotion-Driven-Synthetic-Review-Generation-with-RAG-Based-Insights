import os
import django

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'cinema_review_system.settings')
django.setup()

from emotion_app.models import MovieReview
import chromadb
from sentence_transformers import SentenceTransformer

print("=" * 60)
print("SYNCING DJANGO REVIEWS TO CHROMADB")
print("=" * 60)

# Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path="./movie_reviews_db")
collection = chroma_client.get_or_create_collection(name="movie_reviews")

# Initialize embedding model
print("\nLoading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("✓ Model loaded")

# Get all reviews from Django
reviews = MovieReview.objects.all()
total = reviews.count()

print(f"\nFound {total} reviews in Django DB")
print("Syncing to ChromaDB...\n")

# Sync each review
synced = 0
skipped = 0

for i, review in enumerate(reviews, 1):
    try:
        # Check if already exists in ChromaDB
        existing = collection.get(ids=[review.review_id])
        if existing['ids']:
            print(f"  [{i}/{total}] Skipping {review.review_id} - already exists")
            skipped += 1
            continue
        
        # Generate embedding
        embedding = embedder.encode(review.review_text).tolist()
        
        # Add to ChromaDB
        collection.add(
            ids=[review.review_id],
            embeddings=[embedding],
            documents=[review.review_text],
            metadatas=[{
                "emotion": review.emotion,
                "movie_id": review.movie_id,
                "timestamp": review.created_at.isoformat(),
                "review_id": str(review.id)
            }]
        )
        
        print(f"  [{i}/{total}] ✓ Synced {review.review_id} ({review.movie_id} - {review.emotion})")
        synced += 1
        
    except Exception as e:
        print(f"  [{i}/{total}] ✗ Error syncing {review.review_id}: {e}")

print("\n" + "=" * 60)
print(f"SYNC COMPLETE")
print(f"  - Synced: {synced}")
print(f"  - Skipped: {skipped}")
print(f"  - Total in ChromaDB: {collection.count()}")
print("=" * 60)
