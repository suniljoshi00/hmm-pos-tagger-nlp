import data_loader
import hmm
import viterbi
import sys

def calculate_accuracy(true_tags, predicted_tags):
    """
    Computes accuracy of predicted tags against gold tags.
    """
    correct = 0
    total = 0
    
    # Flatten lists
    flat_true = [tag for sent in true_tags for tag in sent]
    flat_pred = [tag for sent in predicted_tags for tag in sent]
    
    if len(flat_true) != len(flat_pred):
        raise ValueError(f"Length mismatch: True {len(flat_true)} vs Pred {len(flat_pred)}")
        
    for t, p in zip(flat_true, flat_pred):
        if t == p:
            correct += 1
        total += 1
        
    return correct / total if total > 0 else 0.0

def main():
    print("--- HMM POS Tagger ---")
    
    # 1. Load Data
    print("Loading datasets...")
    train_file = "dataset/en_ewt-ud-train.conllu"
    test_file = "dataset/en_ewt-ud-test.conllu"
    
    try:
        raw_train_data = data_loader.load_conllu(train_file)
        raw_test_data = data_loader.load_conllu(test_file)
    except FileNotFoundError:
        print("Error: Dataset files not found. Please ensure .conllu files are present.")
        sys.exit(1)
        
    print(f"Training sentences: {len(raw_train_data)}")
    print(f"Test sentences: {len(raw_test_data)}")
    
    # 2. Preprocess Training Data (Handle Unknown Words)
    print("Preprocessing training data...")
    train_data, vocab = data_loader.preprocess_data(raw_train_data, vocab_threshold=1)
    print(f"Vocabulary size: {len(vocab)}")
    
    # 3. Train HMM
    print("Training HMM...")
    model = hmm.HMM()
    model.train(train_data, vocab)
    print(f"Number of tags: {len(model.tags)}")
    
    # 4. Decode Test Data
    print("Decoding test sentences using Viterbi...")
    predicted_tags_all = []
    true_tags_all = []
    
    # For progress tracking
    total_test = len(raw_test_data)
    
    for i, sentence in enumerate(raw_test_data):
        if (i+1) % 100 == 0:
            print(f"Processed {i+1}/{total_test} sentences", end='\r')
            
        words = [word for word, tag in sentence]
        true_tags = [tag for word, tag in sentence]
        
        # Determine best path
        predicted_tags = viterbi.viterbi_decode(model, words)
        
        predicted_tags_all.append(predicted_tags)
        true_tags_all.append(true_tags)

    print(f"\nDecoding complete.")
    
    # 5. Evaluation
    print("Evaluating...")
    accuracy = calculate_accuracy(true_tags_all, predicted_tags_all)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    
    # Optional: Save results
    with open("accuracy.txt", "w") as f:
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n")

if __name__ == "__main__":
    main()
