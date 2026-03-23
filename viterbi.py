def viterbi_decode(hmm, sentence):
    """
    Decodes a sentence using the Viterbi algorithm.
    Returns the most probable sequence of tags.
    """
    words = sentence # List of words
    T = len(words)
    tags = hmm.tags
    N = len(tags)
    # Map tag to index for easier matrix access, though we could use dicts too.
    # Using list of lists for matrices V[i][t]
    
    # Validation: if sentence is empty
    if T == 0:
        return []

    # Initialize Matrices
    # V[i][t] stores the max probability of ending in state tags[i] at time t
    # B[i][t] stores the index of the previous state that led to max prob at V[i][t]
    V = [[0.0] * T for _ in range(N)]
    B = [[0] * T for _ in range(N)]
    
    # Initialization Step (t=0)
    first_word = words[0]
    for i, tag in enumerate(tags):
        init_p = hmm.get_initial_prob(tag)
        emis_p = hmm.get_emission_prob(tag, first_word)
        V[i][0] = init_p * emis_p
        B[i][0] = 0 # No previous state
        
    # Recursion Step (t=1 to T-1)
    for t in range(1, T):
        word = words[t]
        for j, curr_tag in enumerate(tags):
            # Calculate max metric for transition to curr_tag
            # V[j][t] = max_i (V[i][t-1] * P(curr|prev_i) * P(word|curr))
            
            max_prob = -1.0
            best_prev_idx = 0
            
            emis_p = hmm.get_emission_prob(curr_tag, word)
             
            if emis_p > 0:
                for i, prev_tag in enumerate(tags):
                    trans_p = hmm.get_transition_prob(prev_tag, curr_tag)
                    prev_v = V[i][t-1]
                    
                    prob = prev_v * trans_p * emis_p
                    
                    if prob > max_prob:
                        max_prob = prob
                        best_prev_idx = i
            
            V[j][t] = max_prob
            B[j][t] = best_prev_idx
            
    # Backtracking Step
    # 1. Find the best final state
    best_last_tag_idx = 0
    max_final_prob = -1.0
    for i in range(N):
        if V[i][T-1] > max_final_prob:
            max_final_prob = V[i][T-1]
            best_last_tag_idx = i
            
    # 2. Trace back
    best_path_indices = [best_last_tag_idx]
    for t in range(T-1, 0, -1):
        prev_idx = B[best_path_indices[-1]][t]
        best_path_indices.append(prev_idx)
        
    best_path_indices.reverse()
    
    # Map indices back to tags
    best_path_tags = [tags[i] for i in best_path_indices]
    
    return best_path_tags
