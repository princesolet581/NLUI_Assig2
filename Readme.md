
# CSL 7640 – NLU Assignment 2  
## Word Embeddings + Name Generation using RNNs

---

## 📌 Overview

This project implements two major NLP tasks:

### 🔹 Problem 1: Word Embeddings (Word2Vec)
- Trained **CBOW** and **Skip-gram** models on IIT Jodhpur academic corpus
- Performed semantic analysis and clustering
- Visualized embeddings using **PCA** and **t-SNE**

### 🔹 Problem 2: Character-Level Name Generation
- Built three deep learning models:
  - Vanilla RNN
  - Bidirectional LSTM (BLSTM)
  - Attention-based RNN
- Generated names and evaluated using:
  - Novelty Rate
  - Diversity

---

## 📂 Project Structure
├── data/
├── models/
├── results/
├── visualizations/
├── problem1_preprocess.py
├── problem1_train.py
├── problem1_analysis.py
├── problem1_visualize.py
├── problem2_models.py
├── problem2_evaluate.py
├── run_all.py
├── requirements.txt


---

## ⚙️ Installation

```bash
pip install -r requirements.txt

Dependencies include:

PyTorch
NumPy
scikit-learn
matplotlib
nltk
wordcloud

(see requirements.txt )

🚀 How to Run

Run the complete pipeline:

python run_all.py

This executes:

Corpus preprocessing
Word2Vec training
Semantic analysis
Visualization
RNN model training
Evaluation

(see runner script )

📊 Results
🔹 Word Embeddings
CBOW captures global semantic structure
Skip-gram captures fine-grained relationships
🔹 Clustering
Words grouped into:
Degree
Role
Activity
Infrastructure
🔹 Name Generation
Model	Novelty	Diversity
VanillaRNN	66%	96%
BLSTM	100%	66%
AttentionRNN	100%	94%
📈 Observations
Word2Vec
t-SNE shows better separation than PCA
Skip-gram creates tighter clusters
RNN Models
VanillaRNN → simple but repetitive
BLSTM → better learning, less diversity
AttentionRNN → best overall performance
📉 Training Behavior
VanillaRNN: slow convergence
BLSTM: fastest convergence
AttentionRNN: stable and efficient
🧠 Key Learnings
Word embeddings capture semantic meaning effectively
t-SNE is superior for visualization of embeddings
Attention improves sequence generation significantly
📎 Outputs
visualizations/
    ├── wordcloud.png
    ├── cbow_pca.png
    ├── cbow_tsne.png
    ├── sg_pca.png
    ├── sg_tsne.png
    ├── comparison_pca.png
    ├── comparison_tsne.png
    ├── training_loss.png
    ├── eval_comparison.png
✨ Future Improvements
Use Transformer models
Larger dataset for embeddings
Hyperparameter tuning
Better evaluation metrics (BLEU, perplexity)
👨‍💻 Author

Prince Solet
CSL 7640 – Natural Language Understanding