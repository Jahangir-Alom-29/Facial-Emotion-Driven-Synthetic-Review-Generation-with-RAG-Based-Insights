# myapp/chroma_client.py
import chromadb
from django.conf import settings
import os

def get_chroma_client():
    # Persist ChromaDB data in your Django project
    persist_directory = os.path.join(settings.BASE_DIR, 'chroma_data')
    
    client = chromadb.PersistentClient(path=persist_directory)
    return client

def get_or_create_collection(collection_name):
    client = get_chroma_client()
    collection = client.get_or_create_collection(name=collection_name)
    return collection


'''
# myapp/views.py

from .chroma_client import get_or_create_collection
from .models import Document  # Your Django model

def store_document(request):
    # Save metadata in Django DB
    doc = Document.objects.create(
        title=request.POST['title'],
        content=request.POST['content']
    )
    
    # Store embedding in ChromaDB
    collection = get_or_create_collection('documents')
    collection.add(
        documents=[doc.content],
        metadatas=[{"doc_id": doc.id, "title": doc.title}],
        ids=[str(doc.id)]
    )
    
    return JsonResponse({"status": "success"})

'''