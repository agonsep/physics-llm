#!/usr/bin/env python3
"""
Download technical books from Project Gutenberg and combine them into a training corpus.
Focus on electronics, software development, and computing history.
"""

import requests
import os
from pathlib import Path
import time
from urllib.parse import urljoin

# Project Gutenberg books related to electronics and software development
# Verified book IDs (checked as of 2025)
# Format: (book_id, title, description)
TECHNICAL_BOOKS = [
    # Electronics & Physics
    (10615, "Experimental Researches in Electricity", "Faraday - foundational electricity work"),
    (57028, "Experimental Researches in Chemistry and Physics", "Joule - thermodynamics and energy"),

    # Physics Textbooks & Theory
    (40175, "Physics", "Willis E. Tower et al. - Early 20th century physics fundamentals"),
    (15207, "The New Physics and Its Evolution", "Lucien Poincaré - Early physics advancements"),
    (70620, "The Logic of Modern Physics", "P. W. Bridgman - Foundational physics concepts"),
    (65359, "James Clerk Maxwell and Modern Physics", "Richard Glazebrook - Maxwell's contributions"),
    (6753, "A Treatise on Electricity and Magnetism", "James Clerk Maxwell - Classical EM theory"),

    # Mathematics & Logic
    (21076, "Popular Mathematics and Physics", "Practical applications and theory"),

    # Science & Scientific Method
    (10957, "The Art of Scientific Investigation", "Scientific method and problem-solving"),

    # Additional Physics & Mechanics
    (50992, "Elementary Principles of Statistical Mechanics", "Gibbs - Statistical mechanics and thermodynamics"),
    (50880, "Treatise on Thermodynamics", "Planck - Foundational thermodynamics"),
    (65114, "The Wonders of Optics", "Marion - Light and optical phenomena"),
    (66078, "A Treatise on Mechanics", "Kater & Lardner - Classical mechanics principles"),
    (28553, "How it Works", "Williams - Accessible science covering steam, electricity, light, etc."),
]

# Alternative: Books available through Gutendex API
GUTENDEX_KEYWORDS = [
    "electricity",
    "mathematics",
    "physics",
    "engineering",
    "science",
    "logic",
]

def is_valid_english_text(text, min_ascii_ratio=0.85):
    """
    Check if text is English by looking for language metadata and common English words.
    Filters out non-English languages.
    """
    if not text:
        return False

    # Check metadata for language declaration
    if "Language: English" in text:
        return True

    # Reject known non-English declarations
    if any(lang in text for lang in ["Language: Portuguese", "Language: French",
                                       "Language: Spanish", "Language: German",
                                       "Language: Italian", "Language: Dutch"]):
        return False

    # Count printable ASCII characters
    ascii_count = sum(1 for c in text if ord(c) < 128)
    ratio = ascii_count / len(text)

    return ratio >= min_ascii_ratio

def download_book(book_id, output_dir="technical_books"):
    """
    Download a book from Project Gutenberg by ID.
    Returns the file path if successful, None otherwise.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Project Gutenberg plain text URL format
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

    file_path = output_dir / f"book_{book_id}.txt"

    # Skip if already downloaded
    if file_path.exists():
        print(f"✓ Already downloaded: {file_path.name}")
        return file_path

    try:
        print(f"⬇ Downloading book {book_id}...", end=" ", flush=True)
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        text = response.text

        # Validate it's English text
        if not is_valid_english_text(text):
            print(f"✗ Not English text (skipped)")
            return None

        # Write to file
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)

        size_mb = file_path.stat().st_size / (1024 * 1024)
        print(f"✓ ({size_mb:.2f} MB)")

        # Be respectful to Project Gutenberg servers
        time.sleep(1)
        return file_path

    except requests.RequestException as e:
        print(f"✗ Failed: {e}")
        if file_path.exists():
            file_path.unlink()
        return None

def search_gutendex(keyword, max_results=5):
    """
    Search Gutendex API for books matching keywords.
    This provides more flexible searching than hardcoded IDs.
    """
    try:
        url = "https://gutendex.com/books"
        params = {"search": keyword}

        print(f"Searching Gutendex for '{keyword}'...", end=" ", flush=True)
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()
        results = data.get('results', [])[:max_results]

        print(f"Found {len(results)} results")
        return results

    except requests.RequestException as e:
        print(f"✗ Search failed: {e}")
        return []

def download_from_gutendex(book_data, output_dir="technical_books"):
    """Download book from Gutendex metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    book_id = book_data['id']
    title = book_data.get('title', f'book_{book_id}')

    # Get plain text format URL
    formats = book_data.get('formats', {})
    text_url = formats.get('text/plain; charset=utf-8') or formats.get('text/plain')

    if not text_url:
        print(f"✗ No plain text format available for: {title}")
        return None

    file_path = output_dir / f"book_{book_id}_{title[:30]}.txt"

    if file_path.exists():
        print(f"✓ Already downloaded: {file_path.name}")
        return file_path

    try:
        print(f"⬇ Downloading: {title}...", end=" ", flush=True)
        response = requests.get(text_url, timeout=15)
        response.raise_for_status()

        with open(file_path, 'w', encoding='utf-8', errors='ignore') as f:
            f.write(response.text)

        size_mb = file_path.stat().st_size / (1024 * 1024)
        print(f"✓ ({size_mb:.2f} MB)")
        time.sleep(1)

        return file_path

    except requests.RequestException as e:
        print(f"✗ Failed: {e}")
        if file_path.exists():
            file_path.unlink()
        return None

def combine_books(output_dir="technical_books", output_file="technical_corpus.txt"):
    """
    Combine all downloaded books into a single training corpus.
    """
    output_dir = Path(output_dir)
    output_file = Path(output_file)

    if not output_dir.exists():
        print(f"No books directory found: {output_dir}")
        return None

    txt_files = sorted(output_dir.glob("*.txt"))

    if not txt_files:
        print(f"No text files found in {output_dir}")
        return None

    print(f"\nCombining {len(txt_files)} books into corpus...")

    total_size = 0
    with open(output_file, 'w', encoding='utf-8') as outf:
        for i, txt_file in enumerate(txt_files, 1):
            try:
                with open(txt_file, 'r', encoding='utf-8', errors='ignore') as inf:
                    content = inf.read()

                    # Add separator between books
                    outf.write("\n\n" + "="*80 + "\n")
                    outf.write(f"[Book {i}: {txt_file.stem}]\n")
                    outf.write("="*80 + "\n\n")
                    outf.write(content)

                    total_size += len(content)
                    size_mb = txt_file.stat().st_size / (1024 * 1024)
                    print(f"  ✓ {txt_file.name} ({size_mb:.2f} MB)")

            except Exception as e:
                print(f"  ✗ Error reading {txt_file.name}: {e}")

    corpus_size_mb = output_file.stat().st_size / (1024 * 1024)
    print(f"\n✓ Corpus created: {output_file}")
    print(f"  Total size: {corpus_size_mb:.2f} MB")
    print(f"  Total characters: {total_size:,}")

    return output_file

def main():
    """Main script execution."""
    print("="*80)
    print("Project Gutenberg Technical Books Downloader")
    print("="*80)

    output_dir = "technical_books"

    # Phase 1: Download hardcoded technical books
    print("\nPhase 1: Downloading curated technical books...")
    print("-" * 80)

    downloaded_files = []
    for book_id, title, description in TECHNICAL_BOOKS:
        result = download_book(book_id, output_dir)
        if result:
            downloaded_files.append(result)

    print(f"\n✓ Downloaded {len(downloaded_files)} books\n")

    # Combine into corpus
    print("="*80)
    print("Combining books into training corpus...")
    print("-" * 80)
    corpus_file = combine_books(output_dir, "technical_corpus.txt")

    if corpus_file:
        print("\n" + "="*80)
        print("✓ Training corpus ready!")
        print(f"  Location: {corpus_file}")
        print(f"\nNext steps:")
        print(f"  1. Update character-level-llm-optimized.py:")
        print(f"     Change: file_path = Path('ebook-sample.txt')")
        print(f"     To:     file_path = Path('technical_corpus.txt')")
        print(f"  2. Run: python character-level-llm-optimized.py")
        print("="*80)
    else:
        print("✗ Failed to create corpus")

if __name__ == "__main__":
    main()
