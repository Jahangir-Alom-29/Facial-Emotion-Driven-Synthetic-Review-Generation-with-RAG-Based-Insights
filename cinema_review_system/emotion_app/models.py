from django.db import models

class MovieReview(models.Model):
    EMOTION_CHOICES = [
        ('happy', 'Happy'),
        ('sad', 'Sad'),
        ('angry', 'Angry'),
        ('surprise', 'Surprise'),
        ('fear', 'Fear'),
        ('disgust', 'Disgust'),
        ('neutral', 'Neutral'),
    ]
    
    movie_id = models.CharField(max_length=100)
    emotion = models.CharField(max_length=20, choices=EMOTION_CHOICES)
    review_text = models.TextField()
    review_id = models.CharField(max_length=100, unique=True)
    embedding = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.movie_id} - {self.emotion} - {self.created_at}"
