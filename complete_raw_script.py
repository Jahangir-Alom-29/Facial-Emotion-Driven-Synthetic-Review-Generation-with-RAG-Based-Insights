from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from deepface import DeepFace
import cv2
import time
import os
from datetime import datetime

# Load environment variables
load_dotenv()

# ---------------------------------------------------------
# STEP 1: Facial Emotion Detection with Camera
# ---------------------------------------------------------
def detect_emotion_from_camera():
    """
    Capture image from camera and detect facial emotion using DeepFace
    Returns: dominant emotion string or None if no face detected
    """
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not access camera")
        return None
    
    print("📷 Camera activated - Looking for faces...")
    print("Press 'c' to capture image, 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to capture frame")
            break
        
        # Display the camera feed
        cv2.imshow('Facial Emotion Detection - Press c to Capture', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c'):  # Capture image when 'c' is pressed
            # Save the captured frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = f"captured_face_{timestamp}.jpg"
            cv2.imwrite(image_path, frame)
            print(f"📸 Image captured: {image_path}")
            
            try:
                # Analyze emotion using DeepFace
                analysis = DeepFace.analyze(
                    img_path=image_path,
                    actions=['emotion'],
                    enforce_detection=True,
                    detector_backend='opencv',
                    silent=True
                )
                
                if analysis:
                    dominant_emotion = analysis[0]['dominant_emotion']
                    emotion_scores = analysis[0]['emotion']
                    
                    print(f"✅ Emotion detected: {dominant_emotion}")
                    print("📊 Emotion scores:", emotion_scores)
                    
                    # Display emotion on image
                    result_frame = frame.copy()
                    cv2.putText(result_frame, f"Emotion: {dominant_emotion}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    cv2.imshow('Result - Detected Emotion', result_frame)
                    cv2.waitKey(2000)  # Show result for 2 seconds
                    
                    # Clean up captured image
                    if os.path.exists(image_path):
                        os.remove(image_path)
                    
                    cap.release()
                    cv2.destroyAllWindows()
                    
                    return dominant_emotion
                else:
                    print("❌ No face detected in the image")
                    
            except Exception as e:
                print(f"❌ Error in emotion detection: {str(e)}")
                # Clean up on error
                if os.path.exists(image_path):
                    os.remove(image_path)
        
        elif key == ord('q'):  # Quit when 'q' is pressed
            print("👋 Exiting camera...")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    return None

def generate_and_store_review(emotion, movie_id, collection, chain, embedder, review_count):
    """Generate review from emotion and store in vector database"""
    try:
        # Generate review using LLM
        response = chain.invoke({"emotion": emotion})
        review_text = response.content.strip()
        
        print(f"📝 Generated Review: {review_text}")
        
        # Generate vector embedding
        embedding = embedder.encode(review_text).tolist()
        
        # Store in ChromaDB
        review_id = f"{movie_id}_review_{review_count}_{int(time.time())}"
        collection.add(
            ids=[review_id],
            embeddings=[embedding],
            documents=[review_text],
            metadatas=[{
                "emotion": emotion, 
                "movie_id": movie_id,
                "timestamp": datetime.now().isoformat(),
                "review_id": review_count
            }]
        )
        
        print(f"💾 Stored in database with ID: {review_id}")
        print("-" * 80)
        
        return True
        
    except Exception as e:
        print(f"❌ Error generating/storing review: {str(e)}")
        return False

# ---------------------------------------------------------
# STEP 2: Initialize AI Components
# ---------------------------------------------------------
def initialize_ai_components():
    """Initialize LLM, prompt template, and embedding model"""
    # Initialize LLM
    llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task="text-generation",
        temperature=0.7,  # Slightly higher for more creative reviews
        max_new_tokens=150
    )

    model = ChatHuggingFace(llm=llm)

    # Enhanced Prompt Template for movie reviews
    template = """
You are an AI that generates realistic movie reviews based on facial emotions of people exiting a cinema hall.

Emotion detected: {emotion}

Write a natural, believable movie review (2-3 sentences) that reflects this emotion about a movie they just watched.
The review should sound authentic and match the emotional state. Include specific but generic movie elements that could apply to any film.

Examples:
- Happy: "Just watched an incredible film! The storyline was engaging and the characters were so well-developed. Definitely recommending this to all my friends!"
- Sad: "The movie had such a emotional ending that left me in tears. The character development was profound, though it was quite heartbreaking to watch."
- Surprised: "Wow, that plot twist completely caught me off guard! The director really knows how to keep the audience on edge throughout the film."
- Angry: "Disappointed with the poor screenplay and weak character arcs. The movie had so much potential but failed to deliver a coherent story."

Now generate a review for the detected emotion:
"""

    prompt = PromptTemplate.from_template(template)
    chain = prompt | model
    
    # Initialize ChromaDB
    chroma_client = chromadb.Client(Settings(
        persist_directory="./movie_reviews_db"
    ))
    
    collection = chroma_client.get_or_create_collection(name="movie_reviews")
    
    # Initialize embedding model
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    return chain, collection, embedder

# ---------------------------------------------------------
# STEP 3: Query System for Admin
# ---------------------------------------------------------
def query_reviews(collection, embedder, movie_id=None):
    """Query the review database for admin analysis"""
    print("\n🔍 Admin Query System")
    print("Available commands:")
    print("- Type query to search reviews")
    print("- Type 'summary' to get movie summary")
    print("- Type 'exit' to quit")
    
    while True:
        user_input = input("\nEnter your query: ").strip()
        
        if user_input.lower() == 'exit':
            break
        elif user_input.lower() == 'summary':
            generate_movie_summary(collection, movie_id)
            continue
        
        # Search for relevant reviews
        query_embedding = embedder.encode(user_input).tolist()
        
        # Build filter for specific movie if provided
        where_filter = {"movie_id": movie_id} if movie_id else None
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5,
            where=where_filter
        )
        
        print(f"\n📊 Found {len(results['documents'][0])} relevant reviews:")
        for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
            print(f"\n{i+1}. [{meta['emotion'].upper()}] {doc}")
            print(f"   Timestamp: {meta.get('timestamp', 'N/A')}")

def generate_movie_summary(collection, movie_id):
    """Generate summary of all reviews for a movie"""
    print(f"\n📈 Generating summary for movie: {movie_id}")
    
    # Get all reviews for the movie
    where_filter = {"movie_id": movie_id} if movie_id else None
    all_results = collection.get(where=where_filter)
    
    if not all_results['documents']:
        print("❌ No reviews found for this movie")
        return
    
    emotions = [meta.get('emotion', 'unknown') for meta in all_results['metadatas']]
    reviews = all_results['documents']
    
    # Calculate emotion distribution
    from collections import Counter
    emotion_count = Counter(emotions)
    
    print(f"\n🎭 Emotion Distribution:")
    for emotion, count in emotion_count.most_common():
        percentage = (count / len(emotions)) * 100
        print(f"   {emotion.capitalize()}: {count} reviews ({percentage:.1f}%)")
    
    # Calculate overall sentiment score
    sentiment_map = {
        'happy': 1, 'surprise': 0.8, 'neutral': 0.5,
        'sad': 0.3, 'fear': 0.2, 'angry': 0.1, 'disgust': 0.1
    }
    
    avg_sentiment = sum(sentiment_map.get(emotion, 0.5) for emotion in emotions) / len(emotions)
    
    print(f"\n⭐ Overall Sentiment Score: {avg_sentiment:.2f}/1.0")
    
    if avg_sentiment >= 0.7:
        print("💚 Positive audience reception")
    elif avg_sentiment >= 0.4:
        print("💛 Mixed audience reception")
    else:
        print("❤️ Negative audience reception")
    
    print(f"\n📝 Sample Reviews:")
    for i, review in enumerate(reviews[:3], 1):
        print(f"   {i}. {review}")

# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
def main():
    """Main function to run the complete pipeline"""
    print("🎬 Cinema Hall Facial Emotion Review System")
    print("=" * 50)
    
    # Initialize AI components
    chain, collection, embedder = initialize_ai_components()
    
    # Get movie ID from user
    movie_id = input("Enter Movie ID (e.g., MOVIE_001): ").strip() or "MOVIE_001"
    review_count = 0
    
    while True:
        print("\n" + "="*50)
        print("Select Mode:")
        print("1. Detect Emotion & Generate Review")
        print("2. Admin Query System")
        print("3. Exit")
        
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == '1':
            # Single emotion detection
            emotion = detect_emotion_from_camera()
            if emotion:
                success = generate_and_store_review(
                    emotion=emotion,
                    movie_id=movie_id,
                    collection=collection,
                    chain=chain,
                    embedder=embedder,
                    review_count=review_count
                )
                if success:
                    review_count += 1
        
        elif choice == '2':
            # Admin query system
            query_reviews(collection, embedder, movie_id)
        
        elif choice == '3':
            print("👋 Exiting system. Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()