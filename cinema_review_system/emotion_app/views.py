import os
import uuid
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.conf import settings
from .ai_components import AIComponents
from .models import MovieReview
import json
from datetime import datetime
from . import models


# Lazy initialization of AI components
_ai_system = None

def get_ai_system():
    """Lazy initialization of AI components - only create when needed"""
    global _ai_system
    if _ai_system is None:
        _ai_system = AIComponents()
    return _ai_system

def index(request):
    return render(request, 'emotion_app/index.html')

def capture_emotion(request):
    movie_id = request.GET.get('movie_id', 'MOVIE_001')
    context = {'movie_id': movie_id}
    return render(request, 'emotion_app/capture.html', context)

def process_capture(request):
    # Process uploaded image for emotion detection
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            # Save uploaded image
            image_file = request.FILES['image']
            movie_id = request.POST.get('movie_id', 'MOVIE_001')
            
            # Create media directory if it doesn't exist
            media_dir = os.path.join(settings.MEDIA_ROOT, 'captures')
            os.makedirs(media_dir, exist_ok=True)
            
            # Save image with unique filename
            filename = f"capture_{uuid.uuid4().hex[:8]}.jpg"
            image_path = os.path.join(media_dir, filename)
            
            with open(image_path, 'wb+') as destination:
                for chunk in image_file.chunks():
                    destination.write(chunk)
            
            # Detect emotion
            emotion_result = get_ai_system().detect_emotion_from_image(image_path)
            
            # Clean up image file
            if os.path.exists(image_path):
                os.remove(image_path)
            
            if emotion_result['success']:
                # Generate and store review
                review_count = MovieReview.objects.filter(movie_id=movie_id).count()
                review_result = get_ai_system().generate_and_store_review(
                    emotion_result['emotion'], 
                    movie_id, 
                    review_count + 1
                )
                
                if review_result['success']:
                    # Save to Django database as well
                    MovieReview.objects.create(
                        movie_id=movie_id,
                        emotion=emotion_result['emotion'],
                        review_text=review_result['review_text'],
                        review_id=review_result['review_id'],
                        embedding=json.dumps(emotion_result.get('scores', {}))
                    )
                    
                    return JsonResponse({
                        'success': True,
                        'emotion': emotion_result['emotion'],
                        'review': review_result['review_text'],
                        'emotion_scores': emotion_result.get('scores', {})
                    })
                else:
                    return JsonResponse({
                        'success': False,
                        'error': review_result['error']
                    })
            else:
                return JsonResponse({
                    'success': False,
                    'error': emotion_result['error']
                })
                
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': str(e)
            })
    
    return JsonResponse({'success': False, 'error': 'No image provided'})

def admin_dashboard(request):
    movie_id = request.GET.get('movie_id', '')
    query = request.GET.get('query', '')
    results = None
    formatted_results = []
    
    if query:
        try:
            raw_results = get_ai_system().query_reviews(query, movie_id if movie_id else None)
            
            if raw_results and raw_results.get('success'):
                # Format results for template use
                docs = raw_results['results'].get('documents', [[]])[0]
                metadatas = raw_results['results'].get('metadatas', [[]])[0]
                
                # Combine documents with metadata
                for doc, metadata in zip(docs, metadatas):
                    formatted_results.append({
                        'text': doc,
                        'movie_id': metadata.get('movie_id', 'Unknown'),
                        'emotion': metadata.get('emotion', 'unknown'),
                        'timestamp': metadata.get('timestamp', ''),
                        'review_id': metadata.get('review_id', '')
                    })
                
                results = {
                    'success': True,
                    'count': len(formatted_results),
                    'reviews': formatted_results
                }
            else:
                results = raw_results if raw_results else {'success': False, 'error': 'No results returned'}
        except Exception as e:
            results = {
                'success': False,
                'error': f'Error querying reviews: {str(e)}'
            }
    
    context = {
        'movie_id': movie_id,
        'query': query,
        'results': results
    }
    return render(request, 'emotion_app/admin.html', context)

def movie_summary(request):
    """Generate movie summary and analytics"""
    movie_id = request.GET.get('movie_id', '')
    summary = None
    
    if movie_id:
        try:
            summary = get_ai_system().generate_movie_summary(movie_id)
        except Exception as e:
            summary = {
                'success': False,
                'error': f'Error generating summary: {str(e)}'
            }
    
    # Get available movies for dropdown - ensure distinct and ordered
    available_movies = MovieReview.objects.values_list('movie_id', flat=True).order_by('movie_id').distinct()
    
    context = {
        'movie_id': movie_id,
        'summary': summary,
        'available_movies': available_movies
    }
    return render(request, 'emotion_app/summary.html', context)

def get_review_statistics(request):
    try:
        movie_id = request.GET.get('movie_id', '')
        
        if movie_id:
            reviews = MovieReview.objects.filter(movie_id=movie_id)
        else:
            reviews = MovieReview.objects.all()
        
        total_reviews = reviews.count()
        emotion_distribution = {}
        
        # Get emotion counts
        for review in reviews:
            emotion = review.emotion
            emotion_distribution[emotion] = emotion_distribution.get(emotion, 0) + 1
        
        # Get count of unique movies
        unique_movies_count = MovieReview.objects.values('movie_id').distinct().count()
        
        return JsonResponse({
            'success': True,
            'total_reviews': total_reviews,
            'total_movies': unique_movies_count,
            'emotion_distribution': emotion_distribution
        })
    except Exception as e:
        return JsonResponse({
            'success': False,
            'error': str(e)
        }, status=500)