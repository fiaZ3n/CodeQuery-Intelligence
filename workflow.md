# CodeQuery Intelligence
## Complete Project Workflow

**Project Type:** Natural Language Processing (NLP)  
**Primary Tasks:** Programming Question Classification & Duplicate Question Detection

---

# 1. Project Overview

CodeQuery Intelligence is an NLP-based application that analyzes programming questions to:

1. Automatically classify programming questions into predefined categories.
2. Detect previously submitted questions with similar meanings.
3. Retrieve and display the most relevant existing questions.
4. Evaluate and compare different NLP and machine learning models.

The application uses traditional machine learning techniques as its baseline, with Sentence-BERT as an optional advanced approach.

# 2. Overall System Workflow

```mermaid
flowchart TD
    A[Programming Question Dataset] --> B[Data Collection]
    B --> C[Data Cleaning and Validation]
    C --> D[Text Preprocessing]
    D --> E[Feature Extraction]
    E --> F[Prepared Dataset]

    F --> G[Classification Pipeline]
    F --> H[Duplicate Detection Pipeline]

    G --> I[Model Training]
    I --> J[Classification Evaluation]
    J --> K[Trained Classifier]

    H --> L[Question Vectorization]
    L --> M[Similarity Index]
    M --> N[Retrieval Evaluation]
    N --> O[Question Retrieval System]

    K --> P[Backend API]
    O --> P

    P --> Q[Frontend Application]
    Q --> R[Analysis Results]
```

# 3. Phase 1 — Dataset Collection

### Objective
Collect real-world programming questions for training, evaluation and similarity retrieval.

### Primary data source
Stack Exchange Data Dump / Stack Overflow data.

Source: https://archive.org/details/stackexchange

### Required fields

| Field | Description |
|---|---|
| Question ID | Unique question identifier |
| Title | Question title |
| Body | Question description |
| Tags | Original programming tags |
| Source URL | Original question link |
| Creation Date | Question creation date |
| Duplicate Relationships | Known duplicate links, where available |

### Tasks

- Download the required dataset.
- Extract programming questions.
- Remove irrelevant records.
- Check missing values.
- Retain original question IDs.
- Extract duplicate relationships.
- Save the raw dataset without modifying the original data.

**Output:** `raw_questions.csv` and a separate duplicate relationship dataset.

# 4. Phase 2 — Data Preprocessing

### Objective
Prepare programming questions for NLP processing.

### Preprocessing workflow

1. Remove unnecessary HTML markup.
2. Normalize whitespace.
3. Handle missing titles and descriptions.
4. Normalize text carefully.
5. Preserve programming languages and important technical terms.
6. Preserve useful code-related tokens.
7. Combine title and description where appropriate.
8. Save the cleaned text separately from the original text.

### Important consideration

Do not blindly remove programming-related symbols and keywords.

Preserve terms such as:

- C++
- C#
- Python
- Java
- `vector<int>`
- `!=`
- `++`
- `segmentation fault`

### Output

`processed_questions.csv`

# 5. Phase 3 — Question Category Preparation

### Objective
Create a consistent classification target for supervised learning.

Use the following initial categories:

| ID | Category |
|---|---|
| 1 | Debugging & Runtime Errors |
| 2 | Syntax & Compilation |
| 3 | Algorithms & Problem Solving |
| 4 | Data Structures |
| 5 | Complexity & Performance |
| 6 | Language & API Usage |
| 7 | Programming Concepts & Theory |

### Tasks

- Analyze the original tags.
- Map relevant tags to primary categories.
- Identify ambiguous examples.
- Review incorrectly mapped questions.
- Check class distribution.
- Remove or separately document records without reliable labels.

A question should have one primary label for the initial multi-class classification model.

Multi-label classification can be considered as a future extension.

**Output:** A labeled dataset ready for classification.

# 6. Phase 4 — Dataset Splitting

### Objective
Prepare independent training, validation and testing datasets.

Suggested split:

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

### Tasks

- Perform appropriate stratified splitting.
- Keep related duplicate-question groups together.
- Avoid leakage between training and testing datasets.
- Fit vocabulary and feature extraction only on training data.
- Use validation data for model selection and threshold tuning.
- Keep the test set untouched until final evaluation.

**Output:**
- `train.csv`
- `validation.csv`
- `test.csv`

# 7. Phase 5 — Programming Question Classification

### Objective
Predict the primary category of an incoming programming question.

### Classification workflow

```mermaid
flowchart TD
    A[Input Question] --> B[Text Preprocessing]
    B --> C[TF-IDF Vectorization]
    C --> D[Classification Model]
    D --> E[Predicted Category]
    D --> F[Model Confidence or Score]
    E --> G[Classification Result]
    F --> G
```

### Step 1: Feature extraction

Use TF-IDF to convert text into numerical feature vectors.

### Step 2: Train classification models

Implement and compare:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine

### Step 3: Model evaluation

Evaluate each model using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion Matrix

### Step 4: Model selection

Select the best-performing model based on validation performance and class-wise evaluation.

### Step 5: Save model artifacts

Save:

- Fitted TF-IDF vectorizer
- Trained classifier
- Category mapping
- Model configuration
- Evaluation metrics
- Dataset version

**Output:** A trained programming question classification model.

# 8. Phase 6 — Duplicate Question Detection

### Objective
Find existing programming questions that have similar meanings to a newly submitted question.

### Method A: TF-IDF + Cosine Similarity

This is the baseline implementation.

### Workflow

```mermaid
flowchart TD
    A[Existing Question Dataset] --> B[Text Preprocessing]
    B --> C[TF-IDF Vectorization]
    C --> D[Question Vector Index]

    E[New Programming Question] --> F[Text Preprocessing]
    F --> G[Transform Using Fitted Vectorizer]
    G --> H[Cosine Similarity Search]

    D --> H
    H --> I[Retrieve Top K Questions]
    I --> J[Apply Validated Threshold]
    J --> K[Display Similar Questions]
```

### Implementation steps

1. Preprocess all indexed questions.
2. Fit a TF-IDF vectorizer on the indexed corpus.
3. Generate and store question vectors.
4. Preprocess the incoming question.
5. Transform it using the same fitted vectorizer.
6. Calculate cosine similarity against indexed questions.
7. Retrieve the top five candidates.
8. Exclude the same question when applicable.
9. Apply a threshold selected using validation data.
10. Display the retrieved questions and similarity scores.

### Method B: Sentence-BERT + Cosine Similarity

This is the optional advanced implementation.

Use a pretrained Sentence-BERT model to generate semantic embeddings.

The system should:

1. Generate embeddings for existing questions.
2. Store embeddings in a similarity index.
3. Generate an embedding for the incoming question.
4. Retrieve the nearest question embeddings.
5. Rank the retrieved questions by similarity.
6. Evaluate retrieval performance against verified duplicate relationships.

### Model comparison

Compare:

| Method | Feature representation |
|---|---|
| TF-IDF | Word-based numerical vectors |
| Sentence-BERT | Semantic sentence embeddings |

Evaluate both methods using:

- Precision@K
- Recall@K
- Retrieval latency
- F1-score at a validated threshold, where applicable

**Important:** Similarity scores are not duplicate probabilities. Unlinked question pairs must not automatically be treated as verified non-duplicates.

**Output:** A question similarity retrieval system.

# 9. Phase 7 — Model Evaluation and Comparison

### Classification comparison

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| Naive Bayes | Actual result | Actual result | Actual result | Actual result |
| Logistic Regression | Actual result | Actual result | Actual result | Actual result |
| Linear SVM | Actual result | Actual result | Actual result | Actual result |

### Duplicate detection comparison

| Method | Precision@K | Recall@K | F1 | Latency |
|---|---|---|---|---|
| TF-IDF | Actual result | Actual result | Actual result | Actual result |
| Sentence-BERT | Actual result | Actual result | Actual result | Actual result |

All results must come from actual experiments.

Do not insert estimated or fabricated evaluation metrics.

# 10. Phase 8 — Backend Development

### Objective
Connect the trained models to the application.

Recommended backend: Python + FastAPI, unless a suitable backend already exists.

### API workflow

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/health` | GET | Backend and model health |
| `/api/v1/analyze` | POST | Classify and retrieve similar questions |
| `/api/v1/questions` | GET | Search indexed questions |
| `/api/v1/questions/{id}` | GET | Retrieve a question |
| `/api/v1/metrics` | GET | Model evaluation results |
| `/api/v1/datasets/status` | GET | Dataset information |
| `/api/v1/feedback` | POST | Store user feedback |

### Analysis API process

When the frontend submits a question:

1. Validate the request.
2. Preprocess the question.
3. Send the question to the classification service.
4. Send the question to the duplicate detection service.
5. Retrieve the results.
6. Combine the results into one response.
7. Return structured JSON to the frontend.

# 11. Phase 9 — Frontend Application Workflow

Preserve the existing frontend theme and design system.

Implement the following sections:

### 1. Overview

Display:

- Total indexed questions.
- Available categories.
- Verified duplicate relationship count.
- Active classification model.
- Category distribution.
- Recent analyses.
- Model performance summaries.

### 2. Analyze Question

Input:

- Question title.
- Question description.
- Programming language.
- Optional tags.

Results:

- Predicted category.
- Model information.
- Confidence information when supported.
- Top five similar questions.
- Similarity scores.
- Original question links.

### 3. Question Library

Features:

- Search questions.
- Filter by category.
- Filter by programming language.
- View question details.
- View original source links.
- Browse similar questions.

### 4. Model Lab

Display:

- Classification model comparison.
- Accuracy, precision, recall and F1-score.
- Confusion matrix.
- Duplicate detection comparison.
- Retrieval performance.
- Model versions.

### 5. Dataset & Pipeline

Display:

- Dataset information.
- Dataset size.
- Category distribution.
- Data preprocessing status.
- Duplicate relationship information.
- Model training status.
- Model version information.

All frontend data must originate from actual backend responses.

# 12. Phase 10 — Complete User Workflow

```mermaid
flowchart TD
    A[User Opens Application] --> B[Overview Dashboard]
    B --> C[Analyze Question]
    C --> D[Enter Programming Question]
    D --> E[Submit Question]
    E --> F[Backend Validation]
    F --> G[Text Preprocessing]

    G --> H[Question Classification]
    G --> I[Duplicate Question Retrieval]

    H --> J[Predicted Category]
    I --> K[Top Similar Questions]

    J --> L[Combined Analysis Response]
    K --> L

    L --> M[Display Results]
    M --> N[User Reviews Similar Questions]
    N --> O[Submit Feedback]
    O --> P[Store Feedback]
```

# 13. Phase 11 — Testing and Quality Assurance

### Data testing

- Verify required columns.
- Check missing values.
- Check invalid question IDs.
- Verify category mappings.
- Validate duplicate relationships.
- Check for data leakage.

### Classification testing

- Test model loading.
- Test predictions.
- Test unknown and malformed input.
- Test category mapping.
- Verify metrics.

### Duplicate detection testing

- Test exact-match retrieval.
- Test semantically similar questions.
- Test unrelated questions.
- Test self-match exclusion.
- Test retrieval ranking.
- Test threshold behavior.

### API testing

- Valid input.
- Invalid input.
- Empty input.
- Excessively long input.
- Model unavailable.
- Dataset unavailable.
- Database errors.

### Frontend testing

- Form validation.
- API connectivity.
- Loading states.
- Error states.
- Empty states.
- Results rendering.
- Responsive layout.

# 14. Phase 12 — Final Deliverables

The final project should contain:

- Complete frontend application.
- Working backend.
- Real programming question dataset.
- Data preprocessing pipeline.
- Classification models.
- Duplicate question retrieval system.
- Trained model artifacts.
- Evaluation reports.
- API documentation.
- Database implementation.
- Automated tests.
- Project README.
- Architecture documentation.
- Final project report.

---

# 15. Final Development Order

Follow this order during implementation.

| Order | Task | Expected deliverable |
|---|---|---|
| 01 | Repository inspection | Technical audit |
| 02 | Application layout | Five functional page structures |
| 03 | Backend foundation | Running API |
| 04 | Dataset collection | Raw dataset |
| 05 | Data preprocessing | Cleaned dataset |
| 06 | Category preparation | Labeled dataset |
| 07 | Classification | Trained classifier |
| 08 | Duplicate detection | Working retrieval system |
| 09 | Model evaluation | Actual evaluation reports |
| 10 | Frontend integration | Connected application |
| 11 | Testing | Executed test results |
| 12 | Documentation | Complete project documentation |

## Important Development Rules

1. Preserve the existing frontend theme.
2. Do not generate fake model predictions.
3. Do not fabricate datasets or evaluation metrics.
4. Do not claim that an implementation works without testing it.
5. Keep preprocessing and inference consistent.
6. Prevent data leakage during model evaluation.
7. Use real programming-question data.
8. Keep the architecture modular.
9. Build and test one phase at a time.
10. Document assumptions and blockers clearly.

**Final Goal:** A fully functional NLP application that can classify programming questions, retrieve semantically similar existing questions, and demonstrate the performance of its underlying machine learning models using real experimental results.