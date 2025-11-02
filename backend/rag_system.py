"""
RAG System using FAISS and ruri-v3-30m embedding model
"""
import os
import json
import pickle
from typing import List, Dict, Optional
import numpy as np
import faiss
from transformers import AutoTokenizer, AutoModel
import torch

# Fix for M1/M2 Mac segmentation fault - restrict OpenMP threads
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'


class RAGSystem:
    """RAG system for storing and retrieving text using FAISS vector database"""

    def __init__(self, index_path: str = "data/faiss_index", model_name: str = "cl-nagoya/ruri-v3-30m"):
        """
        Initialize RAG system

        Args:
            index_path: Path to store FAISS index
            model_name: Name of the embedding model (default: ruri-v3-30m)
        """
        self.index_path = index_path
        self.model_name = model_name
        self.dimension = 256  # ruri-v3-30m outputs 256-dimensional vectors

        # Create directory if it doesn't exist
        os.makedirs(index_path, exist_ok=True)

        # Load embedding model
        print(f"Loading embedding model: {model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            print("Tokenizer loaded successfully")

            # Load model with safe settings for M1 Mac
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,  # Use float32 for stability
                attn_implementation="eager",  # Disable Flash Attention for M1 Mac compatibility
            )
            print("Model loaded successfully")

            # Explicitly move to CPU if not already there
            self.model = self.model.cpu()
            self.model.eval()
            print("Model set to eval mode on CPU")

        except Exception as e:
            print(f"Error loading model: {e}")
            raise

        # Initialize or load FAISS index
        self.index = None
        self.texts = []
        self.load_index()

    def _mean_pooling(self, model_output, attention_mask):
        """Mean pooling for sentence embeddings"""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def encode_text(self, text: str, prefix: str = "") -> np.ndarray:
        """
        Encode text to vector using ruri-v3-30m

        Args:
            text: Input text to encode
            prefix: Prefix for the text (empty for semantic meaning,
                   "検索クエリ: " for queries, "検索文書: " for documents)

        Returns:
            256-dimensional numpy array
        """
        try:
            print(f"[RAG] Encoding text with prefix: '{prefix}', length: {len(text)}")

            # Apply prefix as per ruri-v3 specification
            full_text = prefix + text

            # Tokenize
            encoded_input = self.tokenizer(
                full_text,
                padding=True,
                truncation=True,
                max_length=512,  # Reduce from 8192 to avoid memory issues
                return_tensors='pt'
            )

            print(f"[RAG] Tokenization complete, input shape: {encoded_input['input_ids'].shape}")

            # Generate embeddings
            with torch.no_grad():
                print(f"[RAG] Running model inference...")
                model_output = self.model(**encoded_input)
                print(f"[RAG] Model inference complete")

                sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
                # Normalize embeddings
                sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)

                print(f"[RAG] Embeddings normalized")

            result = sentence_embeddings.cpu().numpy()[0]
            print(f"[RAG] Encoding complete, vector shape: {result.shape}")
            return result

        except Exception as e:
            print(f"[RAG] ERROR in encode_text: {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    def add_text(self, text: str) -> None:
        """
        Add text to the vector database

        Args:
            text: Text to add to the database
        """
        # Encode text with document prefix
        vector = self.encode_text(text, prefix="検索文書: ")

        # Add to FAISS index
        if self.index is None:
            # Create new index if doesn't exist
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product for normalized vectors

        # Reshape vector for FAISS (needs to be 2D)
        vector = vector.reshape(1, -1).astype('float32')
        self.index.add(vector)

        # Store text
        self.texts.append(text)

        # Save index
        self.save_index()

    def search(self, query: str, k: int = 5) -> List[Dict[str, any]]:
        """
        Search for similar texts in the database

        Args:
            query: Query text
            k: Number of results to return

        Returns:
            List of dictionaries containing text and similarity score
        """
        try:
            print(f"[RAG] Searching for query: '{query}', k={k}")

            if self.index is None or self.index.ntotal == 0:
                print(f"[RAG] Index is empty, returning no results")
                return []

            # Encode query with query prefix
            query_vector = self.encode_text(query, prefix="検索クエリ: ")
            query_vector = query_vector.reshape(1, -1).astype('float32')

            print(f"[RAG] Query vector prepared, searching FAISS index...")

            # Search in FAISS
            k = min(k, self.index.ntotal)  # Ensure k doesn't exceed number of items
            distances, indices = self.index.search(query_vector, k)

            print(f"[RAG] FAISS search complete, formatting results...")

            # Format results
            results = []
            for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.texts):
                    results.append({
                        "text": self.texts[idx],
                        "score": float(dist),
                        "rank": i + 1
                    })

            print(f"[RAG] Search complete, found {len(results)} results")
            return results

        except Exception as e:
            print(f"[RAG] ERROR in search: {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            return []  # Return empty list instead of crashing

    def save_index(self) -> None:
        """Save FAISS index and texts to disk"""
        if self.index is not None:
            # Save FAISS index
            index_file = os.path.join(self.index_path, "faiss.index")
            faiss.write_index(self.index, index_file)

            # Save texts
            texts_file = os.path.join(self.index_path, "texts.pkl")
            with open(texts_file, 'wb') as f:
                pickle.dump(self.texts, f)

    def load_index(self) -> None:
        """Load FAISS index and texts from disk"""
        index_file = os.path.join(self.index_path, "faiss.index")
        texts_file = os.path.join(self.index_path, "texts.pkl")

        if os.path.exists(index_file) and os.path.exists(texts_file):
            # Load FAISS index
            self.index = faiss.read_index(index_file)

            # Load texts
            with open(texts_file, 'rb') as f:
                self.texts = pickle.load(f)

            print(f"Loaded index with {self.index.ntotal} vectors")
        else:
            print("No existing index found. Starting fresh.")
            self.index = faiss.IndexFlatIP(self.dimension)
            self.texts = []

    def get_stats(self) -> Dict[str, int]:
        """Get statistics about the vector database"""
        return {
            "total_texts": len(self.texts),
            "index_size": self.index.ntotal if self.index else 0
        }
