import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Configuration
INPUT_DIR = "./input_pdfs"  # Directory containing all your PDF files
CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "embeddinggemma:latest"

# Number of chunks embedded per call to Ollama. The original script sent ALL
# chunks (29,663 in your run) to embed_documents() in one shot. That overloads
# the local model runner (separate subprocess Ollama spawns to actually run
# the model) and it crashes mid-request -- which surfaces as
# "connection reset by peer" rather than a normal error. Keeping batches small
# avoids that. If you still see crashes/resets, drop this lower (e.g. 20).
BATCH_SIZE = 50


def load_pdfs_with_progress(input_dir):
    """Load each PDF one at a time instead of via PyPDFDirectoryLoader, which
    loads the whole directory in a single opaque call and gives no feedback
    until every file is done. With 10k+ pages this can take a long time with
    zero output, making it impossible to tell "slow" apart from "stuck on a
    corrupted file". This also means one bad PDF gets skipped (logged) rather
    than crashing the whole run.
    """
    pdf_paths = sorted(glob.glob(os.path.join(input_dir, "*.pdf")))
    if not pdf_paths:
        return []

    print(f"Found {len(pdf_paths)} PDF file(s). Loading...")
    all_docs = []
    for i, path in enumerate(pdf_paths, start=1):
        filename = os.path.basename(path)
        try:
            file_docs = PyPDFLoader(path).load()
            all_docs.extend(file_docs)
            print(f"  [{i}/{len(pdf_paths)}] {filename}: {len(file_docs)} pages "
                  f"(running total: {len(all_docs)} pages)")
        except Exception as e:
            print(f"  [{i}/{len(pdf_paths)}] {filename}: FAILED to load ({e}) -- skipping this file")
    return all_docs


def ingest_pdfs():
    # 1. Ensure the directory exists
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"Created directory '{INPUT_DIR}'. Please add your PDFs there and run the script again.")
        return

    print(f"Scanning '{INPUT_DIR}' for PDF files...")

    # 2. Load all PDFs in the directory, one file at a time, with progress logging
    docs = load_pdfs_with_progress(INPUT_DIR)

    if not docs:
        print(f"No PDFs found in '{INPUT_DIR}'.")
        return

    print(f"Successfully loaded {len(docs)} total pages across all PDFs.")

    # Optional: Append custom metadata
    # The loader already adds 'source' and 'page' automatically, but 'source' is
    # the full path (e.g. "./input_pdfs/rocket_manual.pdf"). Pull out just the
    # filename so it's easy to filter/display/group by document later.
    for doc in docs:
        doc.metadata["category"] = "knowledge_base"
        doc.metadata["filename"] = os.path.basename(doc.metadata.get("source", ""))

    # 3. Split into chunks
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(docs)
    total_chunks = len(chunks)
    print(f"Generated {total_chunks} chunks. Initializing Ollama embeddings...")

    # 4. Generate Embeddings & Store in Chroma -- IN BATCHES
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH
    )

    print(f"Inserting chunks into ChromaDB in batches of {BATCH_SIZE}...")
    inserted = 0
    failed_chunks = []

    for start in range(0, total_chunks, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        end = min(start + BATCH_SIZE, total_chunks)
        try:
            vector_store.add_documents(batch)
            inserted += len(batch)
            print(f"  Inserted {end}/{total_chunks} chunks")
        except Exception as e:
            print(f"  Batch {start}-{end} failed ({e}). Retrying chunk-by-chunk...")
            # Fall back to one-at-a-time so a single problematic chunk
            # doesn't sacrifice the whole batch.
            for j, single_doc in enumerate(batch):
                try:
                    vector_store.add_documents([single_doc])
                    inserted += 1
                except Exception as inner_e:
                    src = single_doc.metadata.get("source")
                    page = single_doc.metadata.get("page")
                    print(f"    Skipped chunk {start + j} (source={src}, page={page}): {inner_e}")
                    failed_chunks.append((src, page))

    print(f"\nIngestion complete! Inserted {inserted}/{total_chunks} chunks into {CHROMA_PATH}")
    if failed_chunks:
        print(f"Warning: {len(failed_chunks)} chunks failed to embed and were skipped:")
        for src, page in failed_chunks[:20]:
            print(f"  - {src} (page {page})")
        if len(failed_chunks) > 20:
            print(f"  ... and {len(failed_chunks) - 20} more")


if __name__ == "__main__":
    ingest_pdfs()