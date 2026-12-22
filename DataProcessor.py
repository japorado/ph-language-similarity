#!/usr/bin/env python3
"""
Multilingual Bible Preprocessing Pipeline
Focus: Malayo-Polynesian and Philippine Languages
"""

import os
import re
import pandas as pd
import numpy as np
import pdfplumber
import PyPDF2
import pytesseract
from PIL import Image
import logging
from nltk.util import ngrams
from collections import Counter
import unicodedata
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import nltk
import warnings

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
except:
    pass

warnings.filterwarnings('ignore')


class BibleProcessor:
    def __init__(self, base_path="./data"):
        self.base_path = Path(base_path)
        self.setup_directories()
        self.setup_logging()

    def setup_directories(self):
        directories = [
            'raw_pdfs', 'extracted_texts', 'cleaned_texts',
            'tokens', 'features/wordlists', 'features/ngrams',
            'features/similarity', 'reports'
        ]
        for d in directories:
            (self.base_path / d).mkdir(parents=True, exist_ok=True)

    def setup_logging(self):
        log_file = self.base_path / "reports" / "processing_log.txt"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def extract_text_from_pdf(self, pdf_path):
        """
        Extract text from a PDF using pdfplumber.
        Falls back to OCR (pytesseract) if minimal text is extracted.
        """
        try:
            # Try pdfplumber first
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

            # If almost nothing was extracted → OCR fallback
            if len(text.strip()) < 200:
                self.logger.info(f"Low text detected in {pdf_path.name}, switching to OCR...")
                ocr_text = ""
                with pdfplumber.open(pdf_path) as pdf:
                    for page in pdf.pages:
                        img = page.to_image()
                        pil_img = img.original
                        ocr_text += pytesseract.image_to_string(pil_img, lang='eng') + "\n"

                if len(ocr_text.strip()) > len(text.strip()):
                    return ocr_text, "OCR"

            return text, "pdfplumber"

        except Exception as e:
            error_msg = f"PDF extraction error ({pdf_path}): {e}"
            self.logger.error(error_msg)
            return "", error_msg

    def fix_spacing_errors(self, text):
        """Fix run-on sentences and merged phrases"""
        # Fix obvious spacing issues
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between lower and upper
        text = re.sub(r'(\w)([.!?])(\w)', r'\1\2 \3', text)  # Space after punctuation
    
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
    
        return text.strip()
    
    def remove_copyright_blocks(self, text):
        """Remove copyright and licensing information"""
        copyright_patterns = [
            r'copyright[^.!?]*[.!?]',
            r'©[^.!?]*[.!?]',
            r'Wycliffe[^.!?]*[.!?]',
            r'Bible Translators[^.!?]*[.!?]',
            r'Creative Commons[^.!?]*[.!?]',
            r'license[^.!?]*[.!?]',
            r'attribution[^.!?]*[.!?]',
            r'noncommercial[^.!?]*[.!?]',
            r'no derivative[^.!?]*[.!?]',
            r'all rights reserved[^.!?]*[.!?]',
            r'Haiola[^.!?]*[.!?]',
            r'XeLaTeX[^.!?]*[.!?]',
            r'PDF generated using[^.!?]*[.!?]',
            r'source files dated[^.!?]*[.!?]',
            r'translation text is made available[^.!?]*[.!?]',
            r'creativecommons\.org/licenses[^.!?]*[.!?]'
        ]
        
        for pattern in copyright_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        return text
    
    def remove_bible_markers(self, text):
        """Remove verse numbers, chapter markers, and book names"""
        # Remove verse patterns: 1:1, 3-5, (John 3:16), etc.
        text = re.sub(r'\(\s*\w+\s*\d+:\d+\s*\)', '', text)  # (John 3:16)
        text = re.sub(r'\b\d+[:\-]\d+\b', '', text)  # 1:1, 3-5
        text = re.sub(r'\b\d+[:\-]\d+[:\-]\d+\b', '', text)  # 1:1:1
        
        return text
    
    def remove_all_numerical_values(self, text):
        """Remove all numerical patterns and digits"""
        # Remove standalone numbers
        text = re.sub(r'\b\d+\b', '', text)
        
        # Remove Roman numerals
        text = re.sub(r'\b[IVXLCDM]+\b', '', text)
        
        # Remove alphanumeric blends
        text = re.sub(r'\b[a-zA-Z]+\d+[a-zA-Z]*\b', '', text)
        text = re.sub(r'\b\d+[a-zA-Z]+\b', '', text)
        
        # Remove date formats
        text = re.sub(r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b', '', text)
        
        # Remove any remaining digits
        text = re.sub(r'\d+', '', text)
        
        return text
    
    def normalize_text(self, text):
        """Normalize text: lowercase, remove punctuation, normalize diacritics"""
        # Convert to lowercase
        text = text.lower()
        
        # Normalize diacritics and special characters
        text = unicodedata.normalize('NFKD', text)
        text = ''.join(c for c in text if not unicodedata.combining(c))
        
        # Fix common encoding artifacts
        text = text.replace('â€"', '-').replace('â€™', "'")
        text = text.replace('\xad', '').replace('\xa0', ' ')
        
        # Remove punctuation and special characters
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()

    def clean_and_normalize_text(self, text, language):
        """Comprehensive text cleaning and normalization"""
        original_length = len(text)
        
        # Remove copyright and licensing blocks
        text = self.remove_copyright_blocks(text)
        
        # Remove Bible structural markers
        text = self.remove_bible_markers(text)
        
        # Remove all numerical values
        text = self.remove_all_numerical_values(text)
        
        # Normalize text
        text = self.normalize_text(text)
        
        # Fix spacing errors
        text = self.fix_spacing_errors(text)
        
        cleaned_length = len(text)
        self.logger.info(f"Cleaned {language}: {original_length} → {cleaned_length} chars "
                        f"({cleaned_length/original_length*100:.1f}% remaining)")
        
        return text
    
    def generate_ngram_profile(self, text, n):
        """Generate character n-gram frequency profiles"""
        # Character n-grams from text
        ngram_strings = [text[i:i+n] for i in range(len(text) - n + 1)]
        
        # Count frequencies
        ngram_counts = Counter(ngram_strings)
        total_count = sum(ngram_counts.values())
        
        # Convert to relative frequencies
        ngram_profile = {}
        for gram, count in ngram_counts.items():
            ngram_profile[gram] = count / total_count if total_count > 0 else 0
        
        return ngram_profile
    
    def compute_language_similarity(self, ngram_profiles, similarity_type='cosine'):
        """Compute similarity matrix between language n-gram profiles"""
        languages = list(ngram_profiles.keys())
        n_features = 1000  # Use top n-grams as features
        
        # Get all unique n-grams across languages
        all_ngrams = set()
        for profile in ngram_profiles.values():
            all_ngrams.update(profile.keys())
        
        # Select top n-grams by overall frequency
        overall_freq = Counter()
        for profile in ngram_profiles.values():
            overall_freq.update(profile)
        
        top_ngrams = [ngram for ngram, _ in overall_freq.most_common(n_features)]
        
        # Create feature matrix
        feature_matrix = []
        for lang in languages:
            profile = ngram_profiles[lang]
            features = [profile.get(ngram, 0) for ngram in top_ngrams]
            feature_matrix.append(features)
        
        # Compute cosine similarity
        similarity_matrix = cosine_similarity(feature_matrix)
        
        # Create DataFrame
        similarity_df = pd.DataFrame(
            similarity_matrix,
            index=languages,
            columns=languages
        )
        
        return similarity_df
    
    def save_processing_summary(self, summary_data):
        """Generate and save processing summary report"""
        report_path = self.base_path / "reports" / "processing_summary.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("MULTILINGUAL BIBLE PROCESSING SUMMARY REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Total Languages Processed: {summary_data['total_languages']}\n")
            f.write(f"Total Output Files Generated: {summary_data['total_files']}\n\n")
            
            f.write("LANGUAGE DETAILS:\n")
            f.write("-" * 30 + "\n")
            
            for lang, stats in summary_data['language_stats'].items():
                f.write(f"\n{lang.upper()}:\n")
                f.write(f"  Extraction Method: {stats['extraction_method']}\n")
                f.write(f"  Original Text Length: {stats['original_chars']:,} chars\n")
                f.write(f"  Cleaned Text Length: {stats['cleaned_chars']:,} chars\n")
                f.write(f"  Word Count: {stats['word_count']:,}\n")
                f.write(f"  Unique Words: {stats['unique_words']:,}\n")
                f.write(f"  4-gram Count: {stats['ngram_count']:,}\n")
            
            f.write(f"\nPROCESSING LOGS:\n")
            f.write("-" * 20 + "\n")
            # Read and append the processing log
            log_file = self.base_path / "reports" / "processing_log.txt"
            if log_file.exists():
                with open(log_file, 'r', encoding='utf-8') as log_f:
                    f.write(log_f.read())
    
    def process_bibles(self):
        """Main processing pipeline for all Bible PDFs"""
        pdf_dir = self.base_path / "raw_pdfs"
        pdf_files = list(pdf_dir.glob("*.pdf"))
        
        if not pdf_files:
            self.logger.warning("No PDF files found in raw_pdfs directory")
            print("No PDF files found. Please add PDF files to the /data/raw_pdfs/ directory.")
            return
        
        # Storage for processing results
        language_data = {}
        char_ngram_profiles = {}
        summary_data = {
            'total_languages': 0,
            'total_files': 0,
            'language_stats': {}
        }
        
        # Process each PDF
        for pdf_file in pdf_files:
            language_name = pdf_file.stem.lower()
            self.logger.info(f"Processing {language_name} from {pdf_file.name}")
            
            # Extract text
            raw_text, extraction_method = self.extract_text_from_pdf(pdf_file)
            
            if not raw_text.strip():
                self.logger.warning(f"No text extracted from {pdf_file.name}")
                continue
            
            # Save extracted text
            extracted_path = self.base_path / "extracted_texts" / f"{language_name}_extracted.txt"
            with open(extracted_path, 'w', encoding='utf-8') as f:
                f.write(raw_text)
            summary_data['total_files'] += 1
            
            # Clean and normalize
            cleaned_text = self.clean_and_normalize_text(raw_text, language_name)
            cleaned_path = self.base_path / "cleaned_texts" / f"{language_name}_cleaned.txt"
            with open(cleaned_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)
            summary_data['total_files'] += 1
            
            # Simple word splitting for basic analysis (no tokenization)
            words = cleaned_text.split()
            
            # Save words
            tokens_path = self.base_path / "tokens" / f"{language_name}_tokens.txt"
            with open(tokens_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(words))
            summary_data['total_files'] += 1
            
            # Generate word frequency list
            word_freq = Counter(words)
            wordlist_df = pd.DataFrame(
                word_freq.most_common(), 
                columns=['word', 'frequency']
            )
            wordlist_path = self.base_path / "features" / "wordlists" / f"{language_name}_wordlist.csv"
            wordlist_df.to_csv(wordlist_path, index=False, encoding='utf-8')
            summary_data['total_files'] += 1
            
            # Generate character n-gram profiles
            char_4grams = self.generate_ngram_profile(cleaned_text, 4)
            
            # Save character n-grams
            char_ngram_df = pd.DataFrame(
                char_4grams.items(), 
                columns=['4gram', 'frequency']
            ).sort_values('frequency', ascending=False)
            
            char_ngram_path = self.base_path / "features" / "ngrams" / f"{language_name}_char_4grams.csv"
            char_ngram_df.to_csv(char_ngram_path, index=False, encoding='utf-8')
            summary_data['total_files'] += 1
            
            # Store for similarity computation
            language_data[language_name] = {
                'words': words,
                'text': cleaned_text
            }
            char_ngram_profiles[language_name] = char_4grams
            
            # Update summary stats
            summary_data['language_stats'][language_name] = {
                'extraction_method': extraction_method,
                'original_chars': len(raw_text),
                'cleaned_chars': len(cleaned_text),
                'word_count': len(words),
                'unique_words': len(set(words)),
                'ngram_count': len(char_4grams)
            }
            summary_data['total_languages'] += 1
            
            self.logger.info(f"Completed processing {language_name}")
        
        # Compute language similarities (character n-grams only)
        if len(char_ngram_profiles) >= 2:
            char_similarity = self.compute_language_similarity(char_ngram_profiles)
            
            char_sim_path = self.base_path / "features" / "similarity" / "char_4gram_similarity.csv"
            char_similarity.to_csv(char_sim_path, encoding='utf-8')
            summary_data['total_files'] += 1
            
            self.logger.info("Language similarity matrix computed and saved")
        
        # Generate final summary report
        self.save_processing_summary(summary_data)
        
        # Print final summary
        print(f"\nPROCESSING COMPLETED SUCCESSFULLY!")
        print(f"Languages processed: {summary_data['total_languages']}")
        print(f"Total files generated: {summary_data['total_files']}")
        print(f"Summary report: {self.base_path / 'reports' / 'processing_summary.txt'}")
        
        return summary_data

def main():
    print("Multilingual Bible Preprocessing Pipeline")
    print("Focus: Philippine and Malayo-Polynesian Languages")
    print("=" * 60)
    processor = BibleProcessor()
    summary = processor.process_bibles()
    return summary


if __name__ == "__main__":
    main()