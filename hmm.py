
import collections

class HMM:
    def __init__(self):
        self.transition_probs = {} # P(tag|prev_tag)
        self.emission_probs = {}   # P(word|tag)
        self.initial_probs = {}    # P(tag|start)
        self.tags = set()
        self.vocab = set()
        
    def train(self, sentences, vocab):
        """
        Estimates HMM parameters from training data.
        """
        self.vocab = vocab
        
        # Count stores
        tag_counts = collections.defaultdict(int)
        transition_counts = collections.defaultdict(lambda: collections.defaultdict(int))
        emission_counts = collections.defaultdict(lambda: collections.defaultdict(int))
        start_counts = collections.defaultdict(int)
        
        total_sentences = len(sentences)
        
        for sentence in sentences:
            prev_tag = None
            for i, (word, tag) in enumerate(sentence):
                self.tags.add(tag)
                tag_counts[tag] += 1
                emission_counts[tag][word] += 1
                
                if i == 0:
                    start_counts[tag] += 1
                else:
                    transition_counts[prev_tag][tag] += 1
                
                prev_tag = tag
                
        self.tags = sorted(list(self.tags)) # Sort for consistent matrix indexing
        
        # 1. Initial Probabilities P(tag) = Count(tag at start) / Total sentences
        for tag in self.tags:
            self.initial_probs[tag] = start_counts[tag] / total_sentences
            
        # 2. Transition Probabilities P(tag_j | tag_i) = Count(tag_i -> tag_j) / Count(tag_i)
        for prev_tag in self.tags:
            self.transition_probs[prev_tag] = {}
            for curr_tag in self.tags:
                count = transition_counts[prev_tag][curr_tag]
                total = tag_counts[prev_tag]
                # Avoid division by zero if a tag never appears (unlikely in gold data but safe)
                self.transition_probs[prev_tag][curr_tag] = count / total if total > 0 else 0.0

        # 3. Emission Probabilities P(word | tag) = Count(tag emits word) / Count(tag)
        # We need to handle the case where a tag never emits a specific word (Prob = 0)
        # But we only store non-zero emissions for efficiency in sparse dict, 
        # or we can handle it during lookup.
        for tag in self.tags:
            self.emission_probs[tag] = {}
            total_tag_count = tag_counts[tag]
            for word, count in emission_counts[tag].items():
                 self.emission_probs[tag][word] = count / total_tag_count

    def get_initial_prob(self, tag):
        return self.initial_probs.get(tag, 0.0)

    def get_transition_prob(self, prev_tag, curr_tag):
        return self.transition_probs.get(prev_tag, {}).get(curr_tag, 0.0)

    def get_emission_prob(self, tag, word):
        if word not in self.vocab:
            word = '<UNK>'
        return self.emission_probs.get(tag, {}).get(word, 0.0)
