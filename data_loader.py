import collections

def load_conllu(file_path):
    """
    Parses a CoNLL-U file and returns a list of sentences.
    Each sentence is a list of (word, tag) tuples.
    """
    sentences = []
    current_sentence = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_sentence:
                    sentences.append(current_sentence)
                    current_sentence = []
                continue
            
            if line.startswith('#'):
                continue
                
            parts = line.split('\t')
            # CoNLL-U format: ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC
            # We need FORM (index 1) and UPOS (index 3)
            if len(parts) >= 10:
                word = parts[1]
                tag = parts[3]
                current_sentence.append((word, tag))
                
    if current_sentence:
        sentences.append(current_sentence)
        
    return sentences

def preprocess_data(sentences, vocab_threshold=1):
    """
    Replaces low-frequency words with <UNK>.
    Returns processed sentences and a set of known vocabulary words.
    """
    word_counts = collections.defaultdict(int)
    for sentence in sentences:
        for word, tag in sentence:
            word_counts[word] += 1
            
    vocab = {word for word, count in word_counts.items() if count > vocab_threshold}
    vocab.add('<UNK>')
    
    processed_sentences = []
    for sentence in sentences:
        new_sentence = []
        for word, tag in sentence:
            if word in vocab:
                new_sentence.append((word, tag))
            else:
                new_sentence.append(('<UNK>', tag))
        processed_sentences.append(new_sentence)
        
    return processed_sentences, vocab
