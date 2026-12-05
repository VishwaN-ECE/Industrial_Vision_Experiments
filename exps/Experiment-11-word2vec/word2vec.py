
import re
import numpy as np
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from pathlib import Path

# Sample text corpus
corpus = [
    "machine learning is a branch of artificial intelligence",
    "deep learning uses neural networks for learning",
    "artificial intelligence makes machines intelligent",
    "natural language processing works with human language",
    "word embeddings represent words as numerical vectors",
    "word2vec learns word representations from text",
    "neural networks are useful for deep learning",
    "machine learning models learn patterns from data",
    "text processing helps computers understand language",
    "artificial intelligence uses machine learning algorithms",
    "computer vision analyzes images using deep learning",
    "data science uses statistics and machine learning",
    "word vectors capture relationships between words",
    "natural language processing uses word embeddings",
    "deep neural networks learn complex data patterns",
    "computers process text using natural language processing",
    "machine learning and deep learning are AI techniques",
    "word2vec learns relationships between nearby words",
    "artificial intelligence applications include computer vision",
    "neural networks learn useful representations from data"
]

# Text preprocessing
data = [re.sub(r"[^a-z\s]", "", s.lower()).split() for s in corpus]

# Train Word2Vec model
model = Word2Vec(
    sentences=data, vector_size=100, window=5,
    min_count=1, workers=4, sg=1, epochs=100, seed=42
)

print("Word2Vec trained successfully!")
print("Vocabulary size:", len(model.wv))

# Find similar words
print("\nSimilar words:", model.wv.most_similar("learning", topn=5))

# Extract word vectors
words = model.wv.index_to_key
vectors = np.array([model.wv[word] for word in words])

# Reduce dimensions using t-SNE
points = TSNE(
    n_components=2,
    perplexity=min(10, len(words) - 1),
    random_state=42,
    init="pca",
    learning_rate="auto"
).fit_transform(vectors)

# Visualize embeddings
plt.figure(figsize=(12, 8))
plt.scatter(points[:, 0], points[:, 1])

for i, word in enumerate(words):
    plt.annotate(word, points[i])

plt.title("Word2Vec Embeddings Using t-SNE")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.savefig("exps\Experiment-11-word2vec/word2vec_tsne.png", dpi=300, bbox_inches="tight")
plt.tight_layout()

# Save visualization and model
Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

plt.savefig("outputs/word2vec_tsne.png", dpi=300)
plt.show()

model.save("models/custom_word2vec.model")
print("\nModel and visualization saved successfully!")
