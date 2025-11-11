from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from sentence_transformers import SentenceTransformer
import chromadb
from deepface import DeepFace
import time
from datetime import datetime

load_dotenv()

class AIComponents:
    def __init__(self):
        self.chain, self.collection, self.embedder = self.initialize_ai_components()
    
    def detect_emotion_from_image(self, image_path):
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
                
                return {
                    'emotion': dominant_emotion,
                    'scores': emotion_scores,
                    'success': True
                }
            else:
                return {'success': False, 'error': 'No face detected in the image'}
                
        except Exception as e:
            print(f"❌ Error in emotion detection: {str(e)}")
            return {'success': False, 'error': str(e)}

    def initialize_ai_components(self):
        """Initialize LLM, prompt template, and embedding model"""
        try:
            # Initialize LLM
            llm = HuggingFaceEndpoint(
                repo_id="meta-llama/Llama-3.1-8B-Instruct",
                task="text-generation",
                temperature=0.7,
                max_new_tokens=150
            )

            model = ChatHuggingFace(llm=llm)
            # Define prompt template
            template = """
You are an AI that generates realistic movie reviews based on facial emotions of people exiting a cinema hall.

Emotion detected: {emotion}

Write a human like, believable movie review (2-3 sentences) that reflects this emotion about a movie they just watched.
The review should sound authentic and match the emotional state. Include specific but generic movie elements that could apply to any film.

Examples:
- Happy: "Just watched an incredible film! The storyline was engaging and the characters were so well-developed. Definitely recommending this to all my friends!"
- Sad: "The movie had such a emotional ending that left me in tears. The character development was profound, though it was quite heartbreaking to watch."
- Neutral: "The movie was okay, nothing extraordinary but not bad either. It had some good moments and some that could have been better."
- Fear: "That movie got under my skin. Every sound, every shadow felt real — I could not breathe by the end. Even walking out, it felt like something was still watching me."
- Surprised: "Wow, that plot twist completely caught me off guard! The director really knows how to keep the audience on edge throughout the film."
- Angry: "Disappointed with the poor screenplay and weak character arcs. The movie had so much potential but failed to deliver a coherent story."

Now generate a review for the detected emotion:
"""

            prompt = PromptTemplate.from_template(template)
            chain = prompt | model
            
            # Initialize ChromaDB with persistent storage
            chroma_client = chromadb.PersistentClient(path="./movie_reviews_db")
            
            collection = chroma_client.get_or_create_collection(name="movie_reviews")
            
            # Initialize embedding model
            embedder = SentenceTransformer("all-MiniLM-L6-v2")
            
            return chain, collection, embedder
            
        except Exception as e:
            print(f"❌ Error initializing AI components: {str(e)}")
            return None, None, None

    def generate_and_store_review(self, emotion, movie_id, review_count):
        try:
            if not self.chain:
                return {'success': False, 'error': 'AI components not initialized'}
            
            # Generate review using LLM
            response = self.chain.invoke({"emotion": emotion})
            review_text = response.content.strip()
            
            print(f"📝 Generated Review: {review_text}")
            
            # Generate vector embedding
            embedding = self.embedder.encode(review_text).tolist()
            
            # Store in ChromaDB
            review_id = f"{movie_id}_review_{review_count}_{int(time.time())}"
            self.collection.add(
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
            
            return {
                'success': True,
                'review_id': review_id,
                'review_text': review_text,
                'emotion': emotion
            }
            
        except Exception as e:
            print(f"❌ Error generating/storing review: {str(e)}")
            return {'success': False, 'error': str(e)}

    def query_reviews(self, query_text, movie_id=None):
        try:
            if not self.embedder:
                return {'success': False, 'error': 'Embedder not initialized'}
            
            # Search for relevant reviews
            query_embedding = self.embedder.encode(query_text).tolist()
            
            # Build filter for specific movie if provided
            where_filter = {"movie_id": movie_id} if movie_id else None
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=10,
                where=where_filter
            )
            
            return {
                'success': True,
                'results': results,
                'count': len(results['documents'][0]) if results['documents'] else 0
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def generate_movie_summary(self, movie_id):
        """Generate summary of all reviews for a movie using LLM"""
        try:
            # Get all reviews for the movie
            where_filter = {"movie_id": movie_id} if movie_id else None
            all_results = self.collection.get(where=where_filter)
            
            if not all_results['documents']:
                return {'success': False, 'error': 'No reviews found for this movie'}
            
            emotions = [meta.get('emotion', 'unknown') for meta in all_results['metadatas']]
            reviews = all_results['documents']
            
            # Calculate emotion distribution
            from collections import Counter
            emotion_count = Counter(emotions)
            
            # Calculate overall sentiment score
            sentiment_map = {
                'surprise': 1, 'happy': 0.9, 'neutral': 0.5, 'fear': 0.5,
                'sad': 0.3, 'angry': 0.2, 'disgust': 0.1
            }
            
            avg_sentiment = sum(sentiment_map.get(emotion, 0.5) for emotion in emotions) / len(emotions)
            
            sentiment_category = "Positive" if avg_sentiment >= 0.7 else "Mixed" if avg_sentiment >= 0.4 else "Negative"
            
            # Generate LLM-based summary using LangChain
            llm_summary = self._generate_llm_summary(reviews, emotion_count, sentiment_category, len(reviews))
            
            return {
                'success': True,
                'emotion_distribution': dict(emotion_count.most_common()),
                'total_reviews': len(reviews),
                'avg_sentiment': avg_sentiment,
                'sentiment_category': sentiment_category,
                'ai_summary': llm_summary
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _generate_llm_summary(self, reviews, emotion_count, sentiment_category, total_reviews):
        """Generate AI summary of all reviews using LangChain LLM and Prompt Template"""
        try:
            if not self.chain:
                return "AI summary unavailable - components not initialized"
            
            # Prepare emotion distribution text
            emotion_dist_text = ", ".join([f"{count} {emotion}" for emotion, count in emotion_count.most_common()])
            
            # Join all reviews (limit to prevent token overflow)
            all_reviews_text = "\n".join(reviews[:50])  # Limit to first 50 reviews
            
            # Create a summary prompt template
            summary_template = """
You are an expert movie analyst. Based on the following audience reviews collected from facial emotion detection at a cinema, 
generate a comprehensive and insightful summary of the overall audience reception.

Movie Analytics:
- Total Reviews: {total_reviews}
- Overall Sentiment: {sentiment_category}
- Emotion Distribution: {emotion_distribution}

Audience Reviews:
{reviews}

Please provide a concise but comprehensive summary (3-5 sentences) that:
1. Captures the overall audience reaction and sentiment
2. Highlights the dominant emotions and what they indicate about the movie
3. Mentions any notable patterns or mixed reactions
4. Gives an overall assessment of the movie's reception

Summary:
"""
            
            # Create prompt template using LangChain
            summary_prompt = PromptTemplate.from_template(summary_template)
            
            # Create a new chain for summary generation
            llm = HuggingFaceEndpoint(
                repo_id="meta-llama/Llama-3.1-8B-Instruct",
                task="text-generation",
                temperature=0.7,
                max_new_tokens=400  # Increased for summary
            )
            
            summary_model = ChatHuggingFace(llm=llm)
            summary_chain = summary_prompt | summary_model
            
            # Generate summary
            response = summary_chain.invoke({
                "total_reviews": total_reviews,
                "sentiment_category": sentiment_category,
                "emotion_distribution": emotion_dist_text,
                "reviews": all_reviews_text
            })
            
            summary_text = response.content.strip()
            print(f"📊 Generated AI Summary: {summary_text}")
            
            return summary_text
            
        except Exception as e:
            print(f"❌ Error generating LLM summary: {str(e)}")
            return f"Error generating AI summary: {str(e)}"