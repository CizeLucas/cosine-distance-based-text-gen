=====================================================================
Project 1 / My First Chatbot
Course: Python for Databases (EFREI)
Authors: Cizé Lucas and Pâmela Maria
=====================================================================

1. PROJECT OVERVIEW
-------------------
This project is a Python text-analysis and frequency-based chatbot
application built using the TF-IDF (Term Frequency - Inverse Document
Frequency) method and cosine similarity.

It supports two French-language text corpora:
  1. Presidential speeches: 8 inaugural speeches by 6 French presidents.
  2. UNESCO Sustainable Development Goals (SDGs): 17 documents covering
     the 17 Sustainable Development Goals.


2. PROJECT STRUCTURE & FILES
----------------------------
Make sure your project root directory contains the following files and
folders before running the program:

  .
  ├── main.py             # Main program containing all features (Parts I, II, and III)
  ├── stopwords-fr.txt    # French stop-words list (one word per line)
  ├── README.txt          # Project documentation and usage instructions
  ├── speeches/           # Raw .txt files of the 8 French presidential speeches
  └── sdg/                # Raw .txt files of the 17 UNESCO SDGs

Auto-generated directories (created automatically when running main.py):
  ├── cleaned/            # Cleaned copies of the presidential speeches
  └── cleaned_sdg/        # Cleaned copies of the UNESCO SDG documents

Inside main.py, the code is organized into 8 sections:
  1. Settings (paths, constants, contractions, abbreviations, question starters, corpora)
  2. Text cleaning (lowercasing, expansion of contractions/abbreviations, punctuation removal, stop-word filtering)
  3. File reading / writing (listing, reading, writing, and mapping cleaned files back to raw files)
  4. TF-IDF (TF, IDF, TF-IDF matrix, and matrix transposition)
  5. Corpus (builds and caches all TF-IDF data for the selected topic)
  6. Part I features (corpus analysis functions for the presidential speeches)
  7. Chatbot - Part II (question vectorization, cosine similarity, document/sentence extraction, response refinement)
  8. Menus (interactive CLI for topic selection, Part I features, and chatbot mode)


3. REQUIREMENTS
---------------
- Python 3.10 or higher (uses modern type annotations such as `str | None`).
- No external libraries are required; the program uses only the Python
  standard library (`math`, `os`, `re`, `collections`, `pathlib`).


4. HOW TO RUN THE PROGRAM
-------------------------
1. Open a terminal in the project root directory (the folder containing `main.py`).
2. Run the following command:

     python main.py

   (On Windows, if multiple Python versions are installed, you can also run:
    `py -3 main.py`)


5. HOW TO USE THE TOOL
----------------------
Step 1 - Choose a topic:
When the program starts, select one of the available corpora:
  1. Presidential speeches
  2. UNESCO Sustainable Development Goals
  0. Quit

The program will automatically clean the raw text files, build the TF-IDF
matrix, and display the number of loaded documents and unique words.

Step 2 - Navigate the topic menu:
- If you selected "Presidential speeches", you can choose:
    1. Access the Part I features
    2. Enter chatbot mode
    0. Change topic

  The Part I features submenu includes:
    1. Display the presidents (with first names, without duplicates)
    2. Least important words (TF-IDF = 0 in every document)
    3. Words with the highest TF-IDF score
    4. Words most used by President Chirac (excluding stop words)
    5. Who mentioned "Nation" and who said it most
    6. Who talked about climate and/or ecology
    0. Back

- If you selected "UNESCO Sustainable Development Goals", you can choose:
    1. Enter chatbot mode
    0. Change topic

Step 3 - Use Chatbot Mode:
- Type your question in French (since the source documents and vocabulary
  are in French) and press Enter.
- Example questions for Presidential speeches:
    * Peux-tu me dire comment une nation peut prendre soin du climat ?
    * Pourquoi l'écologie est-elle importante ?
- Example questions for UNESCO SDGs:
    * Comment lutter contre la pauvreté dans le monde ?
    * Quel est l'objectif de l'éducation de qualité ?
- By default (`CHATBOT_VERBOSE = True` in `main.py`), the chatbot also
  displays the most relevant document and the question keyword with the
  highest TF-IDF score before printing the refined answer.
- To exit chatbot mode and return to the menu, press Enter on an empty line.
- To quit the program at any time, choose `0` from the main menu or press Ctrl+C.