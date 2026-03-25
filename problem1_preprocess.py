import os
import re
import glob
from collections import Counter
from PyPDF2 import PdfReader
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt

def clean_text(text):
    # Remove formatting artifacts and newlines
    text = re.sub(r'\s+', ' ', text)
    # Lowercase
    text = text.lower()
    # Remove punctuation, numbers and generic non-text artifacts, leaving only alphabets
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    data_dir = "data"
    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    
    all_text = ""
    total_docs = len(pdf_files)
    
    print(f"Found {total_docs} files to process.")
    
    for file_path in pdf_files:
        try:
            reader = PdfReader(file_path)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    all_text += text + " "
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    print("Cleaning text...")
    cleaned_corpus = clean_text(all_text)
    
    print("Tokenizing...")
    tokens = cleaned_corpus.split()
    
    vocab_size = len(set(tokens))
    total_tokens = len(tokens)
    
    print("\n" + "="*30)
    print("=== Dataset Statistics ===")
    print(f"Total Documents: {total_docs}")
    print(f"Total Tokens: {total_tokens}")
    print(f"Vocabulary Size: {vocab_size}")
    print("="*30 + "\n")
    
    # Save cleaned corpus
    os.makedirs("corpus", exist_ok=True)
    corpus_path = os.path.join("corpus", "cleaned_corpus.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        # Save tokens as words separated by spaces.
        # We wrap lines at 100 words for easier file parsing reading by gensim models.
        for i in range(0, len(tokens), 100):
            f.write(" ".join(tokens[i:i+100]) + "\n")
            
    print(f"Saved cleaned corpus to {corpus_path}")

    # Generate Word Cloud
    print("Generating Word Cloud...")
    
    # Remove standard English stopwords before computing frequencies for the word cloud
    word_freq = Counter([t for t in tokens if t not in STOPWORDS])
    
    wc = WordCloud(width=800, height=400, background_color='white', max_words=100)
    wc.generate_from_frequencies(word_freq)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis("off")
    plt.title("Most Frequent Words in IIT Jodhpur Academic/Research Corpus")
    plt.savefig("wordcloud.png", bbox_inches='tight')
    print("Word cloud saved to wordcloud.png.")

if __name__ == "__main__":
    main()
