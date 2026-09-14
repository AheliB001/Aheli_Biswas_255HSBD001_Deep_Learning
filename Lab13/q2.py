"""# Technote: Different Sequence Representations in Deep Learning

## 1. Introduction

Sequence representation means **converting a biological sequence such as DNA, RNA, or protein into numerical values** that a machine-learning or deep-learning model can understand.

Since neural networks cannot directly process letters like `A, T, G, C`, sequences need to be converted into numerical representations.

---

## 2. Common Sequence Representations

| Representation                      | Basic idea                                            | Example for DNA            | Advantages                              | Limitations                                 |
| ----------------------------------- | ----------------------------------------------------- | -------------------------- | --------------------------------------- | ------------------------------------------- |
| **One-hot encoding**                | Each base gets a binary vector                        | A = `[1,0,0,0]`            | Simple, preserves base identity         | High-dimensional for long sequences         |
| **Integer encoding**                | Each base gets one number                             | A=0, T=1, G=2, C=3         | Very simple, memory efficient           | Numbers may imply false relationships       |
| **k-mer representation**            | Sequence divided into groups of k bases               | `ATG`, `TGC`, `GCA`        | Captures local patterns                 | Number of possible k-mers increases rapidly |
| **Frequency representation**        | Counts/frequencies of bases or k-mers                 | A=25%, T=25%, etc.         | Simple and compact                      | Loses sequence order                        |
| **Embedding**                       | Bases/k-mers converted into learned dense vectors     | `ATG → [0.21,-0.45,...]`   | Captures similarities and patterns      | Requires training                           |
| **Pre-trained sequence embeddings** | Representation learned from large biological datasets | DNA/protein → dense vector | Can capture complex biological patterns | More computationally expensive              |

---

## 3. One-Hot Encoding

This is one of the **most commonly used representations for CNNs**.

For DNA:

```text
A → [1, 0, 0, 0]
T → [0, 1, 0, 0]
G → [0, 0, 1, 0]
C → [0, 0, 0, 1]
```

For example:

```text
ATGC
```

becomes:

```text
A → 1 0 0 0
T → 0 1 0 0
G → 0 0 1 0
C → 0 0 0 1
```

This produces a **4 × sequence-length matrix**, which can be directly given to a 1D CNN.

### Advantage

* Simple
* No artificial relationship between bases
* Works well for detecting DNA motifs

### Disadvantage

* Requires more memory for very long sequences.

---

## 4. Integer Encoding

Each nucleotide is assigned a number:

```text
A → 0
T → 1
G → 2
C → 3
```

Thus:

```text
ATGC → [0, 1, 2, 3]
```

### Advantage

* Very simple
* Uses little memory

### Disadvantage

The model may incorrectly interpret the numbers as having an order:

```text
A = 0 < T = 1 < G = 2 < C = 3
```

But biologically, **C is not “greater than” G**.

Therefore, one-hot encoding is generally preferred over simple integer encoding for CNN input.

---

## 5. k-mer Representation

A sequence can be divided into overlapping groups of `k` nucleotides.

For example, for:

```text
ATGCAT
```

with `k = 3`:

```text
ATG
TGC
GCA
CAT
```

These are called **3-mers**.

k-mers can be represented by their counts or frequencies.

### Advantage

They capture **local sequence patterns**, which can be useful because biological motifs often consist of several adjacent nucleotides.

### Disadvantage

The number of possible DNA k-mers is:

$$
4^k
$$

For example:

```text
k = 3 → 4³ = 64
k = 6 → 4⁶ = 4096
k = 10 → 4¹⁰ = 1,048,576
```

So large `k` values can create very high-dimensional representations.

---

## 6. Frequency Representation

Instead of preserving the exact sequence, we can calculate how frequently bases or k-mers occur.

For example:

```text
ATGCGCAA
```

could be represented using nucleotide frequencies:

```text
A = 3/8
T = 1/8
G = 2/8
C = 2/8
```

### Advantage

* Very compact
* Easy to calculate

### Disadvantage

* **Sequence order is lost.**

For example:

```text
ATGC
```

and

```text
CGTA
```

can have the same nucleotide frequencies despite having different orders.

Therefore, this representation is usually not ideal when the **position of a motif matters**.

---

## 7. Sequence Embeddings

An embedding represents a base, k-mer, or entire sequence using a **dense vector of learned numerical values**.

For example:

```text
ATG → [0.24, -0.17, 0.63, 0.41, ...]
```

Unlike one-hot encoding, the values are **learned by the model**.

Embeddings can capture relationships between sequence patterns.

### Advantages

* Dense representation
* Can capture complex relationships
* Useful for large deep-learning models

### Disadvantages

* More difficult to understand
* Requires training or a pre-trained model
* More computationally expensive

---

## 8. Comparison

### One-hot vs Integer vs k-mer vs Embedding

```text
DNA sequence
      ↓
 ┌───────────────┐
 │ Representation│
 └───────────────┘
      ↓
 ┌────┬────┬────┬──────┐
 │One │Int │k-mer│Embed │
 │hot │eger│     │ding  │
 └────┴────┴────┴──────┘
      ↓
 Deep Learning Model
      ↓
 Prediction
```

| Feature               |       One-hot |  Integer |   k-mer | Embedding |
| --------------------- | ------------: | -------: | ------: | --------: |
| Easy to implement     |           ✓✓✓ |      ✓✓✓ |      ✓✓ |         ✓ |
| Preserves order       |             ✓ |        ✓ | Depends |         ✓ |
| Captures local motifs |             ✓ |        ✓ |     ✓✓✓ |       ✓✓✓ |
| Memory efficient      |             ✓ |      ✓✓✓ |      ✓✓ |        ✓✓ |
| Interpretable         |           ✓✓✓ |       ✓✓ |      ✓✓ |         ✓ |
| Suitable for CNN      | **Excellent** | Moderate |    Good | Excellent |

---

## 9. Application in Gene Accessibility Prediction

For **gene/chromatin accessibility prediction**, DNA sequence is usually represented so that a CNN can identify sequence motifs associated with regulatory regions.

A typical workflow is:

```text
DNA sequence
     ↓
One-hot encoding
     ↓
4 × sequence length matrix
     ↓
1D CNN
     ↓
Motif detection
     ↓
Pooling
     ↓
Fully connected layer
     ↓
Accessible / Inaccessible
```

### Why one-hot encoding is a good choice

For the CNN gene-accessibility experiment, **one-hot encoding is the easiest and most appropriate representation** because:

1. DNA has only four bases.
2. It preserves the exact sequence.
3. It does not impose an artificial numerical relationship between bases.
4. CNN filters can learn short DNA motifs.
5. It is simple to implement in PyTorch.

---

## 10. Conclusion

Different sequence representations provide different amounts of information. **Integer encoding** is simple but can introduce misleading numerical relationships. **Frequency representations** are compact but lose sequence order. **k-mer representations** capture local patterns but can become high-dimensional. **One-hot encoding** provides a simple and interpretable representation that is particularly suitable for CNN-based DNA sequence analysis. **Embeddings** provide more powerful learned representations and are useful for advanced deep-learning applications.

**For this lab, I would recommend using one-hot encoding for the gene accessibility CNN experiment.**
"""