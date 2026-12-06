import main

corpus = main.build_corpus("Presidential speeches", main.SPEECHES_DIR, main.CLEANED_DIR)

questions = [
    "Peux-tu me dire comment une nation peut prendre soin du climat ?",
    "Pourquoi l'écologie est importante pour la France ?",
    "Quel est le rôle de la République ?",
    "Comment la nation peut-elle protéger le climat et l'écologie ?",
]

for question in questions:
    print(main.find_question_words_in_corpus(question, corpus["vocabulary"], main.STOP_WORDS))
    q_vec = main.calculate_question_tfidf(
        question,
        corpus["vocabulary"],
        corpus["idf"],
        main.STOP_WORDS,
    )
    cleaned_doc = main.find_most_relevant_document(corpus, q_vec, corpus["file_names"])
    raw_doc = main.raw_file_name(cleaned_doc) if cleaned_doc else None
    word = main.get_highest_tfidf_word_in_question(q_vec, corpus["vocabulary"])
    sentence = main.get_sentence_with_highest_word_tfidf(raw_doc, word, main.SPEECHES_DIR )

    print(f"Question: {question}")
    print(f"  -> Cleaned:  {cleaned_doc}")
    print(f"  -> Original: {raw_doc}\n")
    print(sentence)