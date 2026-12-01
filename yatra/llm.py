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
        # gemini-embedding-2 doesn't use task_type (task goes in the text, see below), but
        # LangChain falls back to RETRIEVAL_DOCUMENT/QUERY when this is empty. UNSPECIFIED
        # is the API's "no task type" value.
        task_type="TASK_TYPE_UNSPECIFIED",
    )


# gemini-embedding-2 expects the task as a text prefix; stored docs and queries must
# use these two formats consistently (Gemini embeddings docs, "Task types with Embeddings 2").
def document_text(title: str, text: str) -> str:
    return f"title: {title} | text: {text}"


def query_text(query: str) -> str:
    return f"task: search result | query: {query}"
