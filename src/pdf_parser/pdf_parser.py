import json
import os
import re
import hashlib
import fitz
import pytesseract
from pdf2image import convert_from_path
from typing import List
from src.core.groq_manager import groq_api
from src.embaddings.embeddings import get_embedding
from src.vector_database.talent_collection import Talent_Collection


chroma = Talent_Collection(r"data\chroma_db")


def generate_cv_id(pdf_path: str) -> str:
    """
    Generate a stable, unique CV ID from the filename + file content hash.
    Same file always gets the same ID. Different files never collide.
    """
    filename = os.path.basename(pdf_path)
    with open(pdf_path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()[:8]
    # e.g. "cv_john_doe_a1b2c3d4"
    stem = os.path.splitext(filename)[0].lower().replace(" ", "_")
    return f"cv_{stem}_{file_hash}"


CHUNK_EXTRACTION_PROMPT = """
You are an information extraction system.

Your task is to extract structured candidate data from raw CV text (this may be a PARTIAL section of the CV).

CV TEXT CHUNK:
{chunk_text}

OUTPUT FORMAT:
Return ONLY valid Markdown using the exact structure below. If a section has no data in this chunk, write "Not specified".

# Candidate Profile (Partial)

## Core Skills
- Explicit skills mentioned

## Experience
- Total years of experience (if inferable)
- Roles (title + company if available)
- Industries

## Responsibilities Alignment
- Responsibilities or achievements expressed as capabilities

## Education
- Degrees, institutions, certifications

## Tools & Technologies
- Tools, frameworks, platforms

## Soft Skills
- Only if clearly stated or strongly implied

## Keywords for Matching
- Important keywords directly from the CV

RULES:
- Do NOT hallucinate
- Normalize terminology
- Remove OCR noise
- Keep concise and structured
- No explanations
"""

MERGE_PROMPT = """
You are a CV data consolidation system.

Below are {n} partial extractions from different page-chunks of the SAME candidate's CV.
Merge them into ONE unified, deduplicated candidate profile.

PARTIAL EXTRACTIONS:
{all_chunks}

OUTPUT FORMAT:
Return ONLY valid Markdown using the exact structure below.

# Candidate Profile

## Core Skills
## Experience
## Responsibilities Alignment
## Education
## Tools & Technologies
## Soft Skills
## Keywords for Matching

## Summary
- 2–4 line professional summary

RULES:
- Deduplicate: do NOT repeat the same skill/role/tool twice
- If the same info appears in multiple chunks, merge into one entry
- If data conflicts, prefer the more specific/detailed version
- Do NOT hallucinate
- Keep concise and structured
"""


class OfflinePDFProcessor:
    def __init__(self, job_uuid: str, ocr_threshold: int = 50, chunk_size: int = 3):
        self.job_uuid = job_uuid
        self.threshold = ocr_threshold
        self.chunk_size = chunk_size  # pages per chunk
        print(f"Processor initialized | job={job_uuid} | chunk_size={chunk_size}")

    def _is_page_scanned(self, page: fitz.Page) -> bool:
        raw_text = page.get_text("text")
        content = raw_text.strip() if isinstance(raw_text, str) else ""
        return len(content) < self.threshold

    def _normalize_text(self, text: str) -> str:
        text = text.replace("•", "-").replace("*", "-")
        text = re.sub(r'[_*-]{2,}', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\. ', '.\n', text)
        return text.strip()

    def _ocr_page(self, pdf_path: str, page_num: int) -> str:
        images = convert_from_path(
            pdf_path,
            first_page=page_num + 1,
            last_page=page_num + 1,
            dpi=300
        )
        return str(pytesseract.image_to_string(images[0])) if images else ""

    def _extract_page_text(self, doc: fitz.Document, pdf_path: str, page_num: int) -> str:
        page = doc[page_num]
        if self._is_page_scanned(page):
            print(f"    Page {page_num + 1}: OCR")
            return self._ocr_page(pdf_path, page_num)
        else:
            print(f"    Page {page_num + 1}: digital")
            raw = page.get_text("text")
            return raw.strip() if isinstance(raw, str) else ""



    def _extract_all_pages(self, doc: fitz.Document, pdf_path: str) -> List[str]:
        """Extract raw text from every page, OCR where needed."""
        pages = []
        for i in range(len(doc)):
            pages.append(self._extract_page_text(doc, pdf_path, i))
        return pages

    def _build_chunks(self, pages: List[str]) -> List[str]:
        """
        Group consecutive pages into text chunks of `chunk_size` pages each.
        Returns a list of joined chunk strings.
        """
        chunks = []
        for start in range(0, len(pages), self.chunk_size):
            chunk_pages = pages[start:start + self.chunk_size]
            raw = "\n\n".join(chunk_pages)
            raw = "\n\n".join(
                line.strip() for line in raw.splitlines() if line.strip()
            )
            chunks.append(self._normalize_text(raw))
        return chunks

    def _extract_chunk(self, chunk_text: str, chunk_idx: int) -> str:
        """Send one chunk to Groq and return structured Markdown."""
        print(f"    Chunk {chunk_idx + 1}: calling LLM…")
        prompt = CHUNK_EXTRACTION_PROMPT.format(chunk_text=chunk_text)
        response = groq_api(prompt)
        return getattr(response, 'text', str(response))

    def _merge_chunks(self, chunk_results: List[str]) -> str:
        """Send all partial extractions to Groq for a single merged profile."""
        if len(chunk_results) == 1:
            # No merge needed for single-chunk CVs
            return chunk_results[0]

        print(f"    Merging {len(chunk_results)} chunks…")
        all_chunks = "\n\n---\n\n".join(
            f"### Chunk {i + 1}\n{text}"
            for i, text in enumerate(chunk_results)
        )
        prompt = MERGE_PROMPT.format(n=len(chunk_results), all_chunks=all_chunks)
        response = groq_api(prompt)
        return getattr(response, 'text', str(response))

    def process_file(self, pdf_path: str) -> dict:
        """
        Full pipeline for one PDF.
        Returns a dict with cv_id, merged_profile, and chunk_profiles.
        """
        cv_id = generate_cv_id(pdf_path)
        print(f"  cv_id: {cv_id}")

        doc = fitz.open(pdf_path)
        num_pages = len(doc)

        if num_pages > 9:
            doc.close()
            raise ValueError(
                f"Skipped: {num_pages} pages exceeds the 9-page limit."
            )

        # 1. Extract raw text per page
        pages = self._extract_all_pages(doc, pdf_path)
        doc.close()

        # 2. Split into 3-page chunks
        chunks = self._build_chunks(pages)
        print(f"  {num_pages} pages → {len(chunks)} chunk(s)")

        # 3. LLM extraction per chunk
        chunk_results = [
            self._extract_chunk(chunk, i)
            for i, chunk in enumerate(chunks)
        ]

        # 4. Merge all chunk results into one unified profile
        merged_profile = self._merge_chunks(chunk_results)

        return {
            "cv_id": cv_id,
            "job_uuid": self.job_uuid,
            "num_pages": num_pages,
            "num_chunks": len(chunks),
            "merged_profile": merged_profile,
            "chunk_profiles": chunk_results,   # kept for debugging
        }

    def run_cycle(self, input_folder: str, output_folder: str):
        os.makedirs(output_folder, exist_ok=True)

        files = [f for f in os.listdir(input_folder) if f.endswith(".pdf")]
        print(f"\nFound {len(files)} PDF(s) in {input_folder}")

        for filename in files:
            input_path = os.path.join(input_folder, filename)
            print(f"\n{'─'*50}")
            print(f"Processing: {filename}")

            try:
                result = self.process_file(input_path)
                cv_id = result["cv_id"]
                merged_profile = result["merged_profile"]

                # 1. Embed + store in ChromaDB
                embedding = get_embedding(merged_profile)
                chroma.add_data_chroma(cv_id, embedding, self.job_uuid)
                print(f" ChromaDB: stored {cv_id}")

                # 2. Save merged profile to disk (.md)
                md_path = os.path.join(output_folder, f"{cv_id}.md")
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(merged_profile)
                print(f" Saved profile: {md_path}")

                # 3. Save full debug JSON to disk 
                debug_path = os.path.join(output_folder, f"{cv_id}_debug.json")
                debug_payload = {
                    "cv_id": cv_id,
                    "source_file": filename,
                    "job_uuid": self.job_uuid,
                    "num_pages": result["num_pages"],
                    "num_chunks": result["num_chunks"],
                    "merged_profile": merged_profile,
                    "chunk_profiles": result["chunk_profiles"],
                }
                with open(debug_path, "w", encoding="utf-8") as f:
                    json.dump(debug_payload, f, indent=2, ensure_ascii=False)
                print(f" Debug JSON: {debug_path}")

            except ValueError as ve:
                print(f"  Skipped {filename}: {ve}")
            except Exception as e:
                print(f" Error processing {filename}: {e}")