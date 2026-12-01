"""Model factories. Model names always come from .env, never from code."""

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from yatra.config import require

EMBED_DIM = 768  # must match vector(768) in sql/schema.sql


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    # Reads GOOGLE_API_KEY from the environment. Cosine distance (<=>) ignores vector length,
    # so search works whether or not the model normalizes truncated vectors.
    return GoogleGenerativeAIEmbeddings(
        model=require("GEMINI_EMBED_MODEL"),
        output_dimensionality=EMBED_DIM,
    )
