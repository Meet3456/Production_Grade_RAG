# ruff: noqa
import json
import os
import sys
import uuid

import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.services.retrieval.embeddings import embed_texts, get_embedding_dim

_logfire_base_url = settings.LOGFIRE_BASE_URL
# if not _logfire_base_url and settings.LOGFIRE_TOKEN and settings.LOGFIRE_TOKEN.startswith("pylf_v2_eu_"):
#     _logfire_base_url = "https://logfire-eu.pydantic.dev"

if settings.LOGFIRE_TOKEN:
    logfire.configure(
        token=settings.LOGFIRE_TOKEN,
        service_name="enterprise-ingestion-service",
        advanced=logfire.AdvancedOptions(base_url=_logfire_base_url)
        if _logfire_base_url
        else None,
    )

# Local folder where parsed + chunked JSON metadata is saved (replaces GCS processed bucket)
PROCESSED_DATA_DIR = "processed_data"

# Initialize Qdrant Client
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""

    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)

    destination_path = os.path.join(folder, f"{filename}.json")

    with open(destination_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    return destination_path


def process_file(file_path: str, filename: str, source_type: str):
    """Parse → chunk → save locally → embed → index in Qdrant."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]

            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office

                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return

            # 2. Chunk the text
            chunks = chunk_text(full_text)
            if not chunks:
                logfire.warning(f"No valid chunks generated for {filename} — skipping.")
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }

            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data locally at {local_path}")

            # 4. Embed the chunks and index in Qdrant
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts(chunks)

                # Create Qdrant points with unique IDs and payloads containing the chunk text , corresponding embeddings and source metadata
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "text": chunk,
                            "source": filename,
                            "source_type": source_type,
                        },
                    )
                    for chunk, vector in zip(chunks, embeddings)
                ]

                qdrant_client.upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=points,
                )

                logfire.info(f"Indexed {len(points)} points to Qdrant from {filename}.")

        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")


def process_data_directory(dir_path: str, source_type: str):
    """Process all files in a given directory."""
    if not os.path.isdir(dir_path):
        logfire.error(f"Provided path is not a directory: {dir_path}")
        return

    with logfire.span("Processing Directory", directory=dir_path, source=source_type):
        # get all the files in the directory , and check wether they are files or directories , if they are files then process them
        files = [
            f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))
        ]

        logfire.info(f"Found {len(files)} files in {dir_path}.")

        for filename in files:
            individual_file_path = os.path.join(dir_path, filename)
            process_file(individual_file_path, filename, source_type)


def run_universal_ingestion(
    base_dir: str, explicit_source_type: str = None, wipe: bool = False
):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to drop and recreate the Qdrant collection before ingestion.
    if --wipe = True then the collection will be dropped and recreated before ingestion. Default is False.
    """

    with logfire.span("Started Universal Ingestion", base_dir=base_dir, wipe=wipe):
        # wipe the collection if requested
        if wipe:
            logfire.info(f"Wiping Qdrant collection: {settings.QDRANT_COLLECTION}")

            if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                qdrant_client.delete_collection(
                    collection_name=settings.QDRANT_COLLECTION
                )
                logfire.info(f"Collection '{settings.QDRANT_COLLECTION}' deleted.")

        # Recreate collection - dimenesion is determined by the embedding model
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            embedding_dim = get_embedding_dim()
            qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=models.VectorParams(
                    size=embedding_dim, distance=models.Distance.COSINE
                ),
            )
            logfire.info(
                f"Collection '{settings.QDRANT_COLLECTION}' created with dimension {embedding_dim}."
            )

        # Route to sub-folders or treat the whole dir as one source
        subdirs = [
            d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
        ]

        # if no sub-folders exist, treat the entire base_dir as a single source type
        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type

            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()

                source_type = (
                    "true"
                    if "true" in base_name
                    else "noisy"
                    if "noisy" in base_name
                    else "general"
                )

            logfire.info(
                f"No sub-folders found — processing '{base_dir}' as '{source_type}'."
            )
            process_data_directory(base_dir, source_type)
        # if sub-folders exist, process each one as a separate source type
        else:
            for subdir in subdirs:
                source_type = (
                    "true"
                    if "true" in subdir.lower()
                    else "noisy"
                    if "noisy" in subdir.lower()
                    else subdir
                )

                logfire.info(
                    f"Processing sub-folder '{subdir}' with source type '{source_type}'."
                )
                process_data_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "data"
    print(f"Starting ingestion for directory: {target_dir} (wipe={wipe_requested})")
    explicit_type = clean_args[2] if len(clean_args) > 2 else None
    print(f"Explicit source type: {explicit_type if explicit_type else 'None'}")

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(
        target_dir, explicit_source_type=explicit_type, wipe=wipe_requested
    )
    logfire.info("Ingestion job completed.")
