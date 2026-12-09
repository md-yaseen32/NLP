"""
HMM POS Tagger using the Viterbi Algorithm
------------------------------------------
Mini-project based on the uploaded NLP report.

Features:
1. Small manually annotated training and test corpus
2. Data preprocessing
3. HMM transition and emission probability estimation
4. Additive (Laplace-style) smoothing
5. Viterbi decoding in log space with backpointers
6. Most-frequent-tag lexical baseline
7. Token accuracy and exact sentence accuracy
8. Unknown-word handling
9. Interactive sentence tagging

Run:
    python hmm_pos_demo.py

No third-party packages are required. Python 3.10+ is recommended.
"""

import argparse
import math
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------
# SECTION 1: DATASET
# ---------------------------------------------------------------------

# Each item is one sentence. Each token is written as word/POS-tag.
# This is the small demonstration corpus included in the project report.
TRAINING_DATA = [
    "the/DT dog/NN runs/VBZ",
    "a/DT cat/NN sleeps/VBZ",
    "the/DT cat/NN runs/VBZ",
    "dogs/NNS run/VBP",
    "cats/NNS sleep/VBP",
    "the/DT book/NN fell/VBD",
    "they/PRP book/VBP tickets/NNS",
    "we/PRP read/VBP books/NNS",
    "a/DT dog/NN sleeps/VBZ",
    "they/PRP run/VBP",
    "dogs/NNS sleep/VBP",
    "we/PRP book/VBP rooms/NNS",
]

TEST_DATA = [
    "the/DT cat/NN sleeps/VBZ",
    "a/DT book/NN fell/VBD",
    "they/PRP book/VBP rooms/NNS",
    "we/PRP read/VBP tickets/NNS",
    "cats/NNS run/VBP",
    "puppy/NN runs/VBZ",
    "they/PRP sleep/VBP",
    "a/DT dog/NN fell/VBD",
]

# Additive smoothing value, as specified in the report.
ALPHA = 0.1

START_TAG = "<START>"
END_TAG = "<END>"
UNKNOWN_TOKEN = "<UNK>"


# ---------------------------------------------------------------------
# SECTION 2: DATA PREPROCESSING
# ---------------------------------------------------------------------

TaggedSentence = List[Tuple[str, str]]


def preprocess_data(raw_sentences: Sequence[str]) -> List[TaggedSentence]:
    """
    Convert strings such as 'the/DT dog/NN' into:
    [('the', 'DT'), ('dog', 'NN')].
    """
    processed_sentences = []

    for sentence_number, sentence in enumerate(raw_sentences, start=1):
        sentence_pairs = []

        for item in sentence.split():
            if "/" not in item:
                raise ValueError(
                    f"Invalid token '{item}' in sentence {sentence_number}. "
                    "Expected the format word/TAG."
                )

            word, tag = item.rsplit("/", 1)
            if not word or not tag:
                raise ValueError(
                    f"Invalid token '{item}' in sentence {sentence_number}."
                )

            sentence_pairs.append((word.lower(), tag))

        if sentence_pairs:
            processed_sentences.append(sentence_pairs)

    return processed_sentences


# ---------------------------------------------------------------------
# SECTION 3: HIDDEN MARKOV MODEL
# ---------------------------------------------------------------------

class HMMPOSTagger:
    """First-order Hidden Markov Model for POS tagging."""

    def __init__(self, alpha: float = ALPHA):
        if alpha <= 0:
            raise ValueError("Smoothing alpha must be greater than zero.")

        self.alpha = alpha

        self.tags: List[str] = []
        self.vocabulary = set()

        self.transition_counts = defaultdict(Counter)
        self.emission_counts = defaultdict(Counter)
        self.tag_counts = Counter()

        self.trained = False

    def train(self, tagged_sentences: Sequence[TaggedSentence]) -> None:
        """Estimate transition and emission counts from tagged sentences."""
        if not tagged_sentences:
            raise ValueError("Training data is empty.")

        self.tags = []
        self.vocabulary = set()
        self.transition_counts = defaultdict(Counter)
        self.emission_counts = defaultdict(Counter)
        self.tag_counts = Counter()

        tag_set = set()

        for sentence in tagged_sentences:
            if not sentence:
                continue

            previous_tag = START_TAG

            for word, tag in sentence:
                word = word.lower()

                tag_set.add(tag)
                self.vocabulary.add(word)

                self.transition_counts[previous_tag][tag] += 1
                self.emission_counts[tag][word] += 1
                self.tag_counts[tag] += 1

                previous_tag = tag

            self.transition_counts[previous_tag][END_TAG] += 1

        if not tag_set:
            raise ValueError("Training data contains no tagged tokens.")

        self.tags = sorted(tag_set)
        self.trained = True

    def _check_trained(self) -> None:
        if not self.trained:
            raise RuntimeError("Train the HMM model before using it.")

    def transition_probability(
        self, previous_tag: str, current_tag: str
    ) -> float:
        """
        P(current_tag | previous_tag), with additive smoothing.
        The possible next states include all POS tags and END.
        """
        self._check_trained()

        possible_next_tags = self.tags + [END_TAG]
        total = sum(self.transition_counts[previous_tag].values())
        count = self.transition_counts[previous_tag][current_tag]

        return (count + self.alpha) / (
            total + self.alpha * len(possible_next_tags)
        )

    def emission_probability(self, word: str, tag: str) -> float:
        """
        P(word | tag), with additive smoothing.
        One extra vocabulary item is reserved for unseen words.
        """
        self._check_trained()

        word = word.lower()
        total = self.tag_counts[tag]
        count = self.emission_counts[tag][word]

        vocabulary_size = len(self.vocabulary) + 1

        return (count + self.alpha) / (
            total + self.alpha * vocabulary_size
        )

    # -----------------------------------------------------------------
    # SECTION 4: VITERBI DECODING
    # -----------------------------------------------------------------

    def viterbi(self, words: Sequence[str]) -> List[str]:
        """
        Find the most probable POS-tag sequence using Viterbi.

        Scores are calculated in log space to avoid numerical underflow.
        Backpointers are used to reconstruct the best sequence.
        """
        self._check_trained()

        words = [word.lower() for word in words]

        if not words:
            return []

        # Initialization for the first word.
        scores: Dict[str, float] = {}
        for tag in self.tags:
            scores[tag] = (
                math.log(self.transition_probability(START_TAG, tag))
                + math.log(self.emission_probability(words[0], tag))
            )

        # backpointers[i][tag] stores the best previous tag at position i+1.
        backpointers = []

        # Recurrence for the remaining words.
        for word in words[1:]:
            new_scores = {}
            current_backpointer = {}

            for current_tag in self.tags:
                best_score = float("-inf")
                best_previous_tag = None

                for previous_tag in self.tags:
                    candidate_score = (
                        scores[previous_tag]
                        + math.log(
                            self.transition_probability(
                                previous_tag, current_tag
                            )
                        )
                        + math.log(
                            self.emission_probability(word, current_tag)
                        )
                    )

                    # Sorted tag order makes tie handling deterministic.
                    if candidate_score > best_score:
                        best_score = candidate_score
                        best_previous_tag = previous_tag

                new_scores[current_tag] = best_score
                current_backpointer[current_tag] = best_previous_tag

            scores = new_scores
            backpointers.append(current_backpointer)

        # Termination: include the transition to END.
        best_final_tag = max(
            self.tags,
            key=lambda tag: (
                scores[tag]
                + math.log(self.transition_probability(tag, END_TAG))
            ),
        )

        # Backtrack from the best final tag.
        best_sequence = [best_final_tag]

        for pointer in reversed(backpointers):
            best_final_tag = pointer[best_final_tag]
            best_sequence.append(best_final_tag)

        best_sequence.reverse()
        return best_sequence

    def most_frequent_tag(self) -> str:
        """Return the most frequent tag in the training corpus."""
        self._check_trained()
        return sorted(
            self.tags,
            key=lambda tag: (-self.tag_counts[tag], tag)
        )[0]

    # -----------------------------------------------------------------
    # SECTION 5: LEXICAL BASELINE
    # -----------------------------------------------------------------

    def baseline_predict(self, words: Sequence[str]) -> List[str]:
        """
        Predict the most frequent training tag for each word.
        For unseen words, use the most frequent overall training tag.
        """
        self._check_trained()

        fallback_tag = self.most_frequent_tag()
        predictions = []

        for word in words:
            word = word.lower()
            word_counts = self.emission_counts

            if word in self.vocabulary:
                # Deterministic tie handling.
                best_tag = sorted(
                    self.tags,
                    key=lambda tag: (-word_counts[tag][word], tag)
                )[0]
                predictions.append(best_tag)
            else:
                predictions.append(fallback_tag)

        return predictions


# ---------------------------------------------------------------------
# SECTION 6: EVALUATION
# ---------------------------------------------------------------------

def evaluate_model(
    model: HMMPOSTagger,
    test_sentences: Sequence[TaggedSentence],
    show_predictions: bool = True,
) -> dict:
    """Calculate token accuracy and exact sentence accuracy."""

    correct_tokens = 0
    total_tokens = 0
    exact_correct = 0
    baseline_correct = 0

    if not test_sentences:
        raise ValueError("Test dataset is empty.")

    for sentence_number, sentence in enumerate(test_sentences, start=1):
        words = [word for word, _ in sentence]
        actual_tags = [tag for _, tag in sentence]

        predicted_tags = model.viterbi(words)
        baseline_tags = model.baseline_predict(words)

        if len(predicted_tags) != len(actual_tags):
            raise RuntimeError("Prediction length does not match gold labels.")

        sentence_correct = predicted_tags == actual_tags
        if sentence_correct:
            exact_correct += 1

        for actual, predicted, baseline in zip(
            actual_tags, predicted_tags, baseline_tags
        ):
            if actual == predicted:
                correct_tokens += 1
            if actual == baseline:
                baseline_correct += 1
            total_tokens += 1

        if show_predictions:
            print(f"\nSentence {sentence_number}: {' '.join(words)}")
            print(f"{'WORD':<15}{'GOLD':<12}{'HMM PREDICTION':<18}{'BASELINE'}")
            print("-" * 58)

            for word, gold, predicted, baseline in zip(
                words, actual_tags, predicted_tags, baseline_tags
            ):
                print(f"{word:<15}{gold:<12}{predicted:<18}{baseline}")

            print(
                f"Sentence correct: {'Yes' if sentence_correct else 'No'}"
            )

    token_accuracy = 100.0 * correct_tokens / total_tokens
    baseline_accuracy = 100.0 * baseline_correct / total_tokens
    sentence_accuracy = 100.0 * exact_correct / len(test_sentences)

    results = {
        "total_tokens": total_tokens,
        "correct_tokens": correct_tokens,
        "incorrect_tokens": total_tokens - correct_tokens,
        "token_accuracy": token_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "exact_sentence_accuracy": sentence_accuracy,
        "total_sentences": len(test_sentences),
        "exact_correct_sentences": exact_correct,
    }

    return results


# ---------------------------------------------------------------------
# SECTION 7: MODEL INFORMATION AND PROBABILITY CHECKS
# ---------------------------------------------------------------------

def display_model_information(model: HMMPOSTagger) -> None:
    """Display the learned tag set and vocabulary."""
    print("\nMODEL INFORMATION")
    print("=" * 55)
    print("POS tags:", ", ".join(model.tags))
    print("Vocabulary size:", len(model.vocabulary))
    print("Vocabulary:", ", ".join(sorted(model.vocabulary)))
    print("Smoothing alpha:", model.alpha)

    print("\nTRANSITION PROBABILITIES (observed transitions)")
    print("-" * 55)

    for previous_tag in [START_TAG] + model.tags:
        for current_tag in model.tags + [END_TAG]:
            count = model.transition_counts[previous_tag][current_tag]
            if count:
                probability = model.transition_probability(
                    previous_tag, current_tag
                )
                print(
                    f"P({current_tag} | {previous_tag}) = "
                    f"{probability:.4f}"
                )

    print("\nEMISSION PROBABILITIES (observed word-tag pairs)")
    print("-" * 55)

    for tag in model.tags:
        for word, count in sorted(model.emission_counts[tag].items()):
            probability = model.emission_probability(word, tag)
            print(f"P({word} | {tag}) = {probability:.4f}")


def check_transition_normalization(model: HMMPOSTagger) -> bool:
    """Check that each transition distribution sums to approximately one."""
    states = [START_TAG] + model.tags
    next_states = model.tags + [END_TAG]

    for previous_tag in states:
        total = sum(
            model.transition_probability(previous_tag, tag)
            for tag in next_states
        )
        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            return False

    return True


def check_emission_normalization(model: HMMPOSTagger) -> bool:
    """Check smoothed emission distributions, including the UNK bucket."""
    for tag in model.tags:
        total = sum(
            model.emission_probability(word, tag)
            for word in model.vocabulary
        )
        total += model.emission_probability(UNKNOWN_TOKEN, tag)

        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            return False

    return True


# ---------------------------------------------------------------------
# SECTION 8: TAG A NEW SENTENCE
# ---------------------------------------------------------------------

def tag_new_sentence(model: HMMPOSTagger, sentence: str) -> None:
    """Tokenize a simple whitespace-separated sentence and display tags."""
    words = sentence.strip().lower().split()

    if not words:
        print("Please enter a non-empty sentence.")
        return

    predicted_tags = model.viterbi(words)

    print("\nINPUT SENTENCE:", sentence)
    print("\nPREDICTED POS TAGS")
    print("-" * 30)

    for word, tag in zip(words, predicted_tags):
        marker = " (unknown word)" if word not in model.vocabulary else ""
        print(f"{word:<18}{tag}{marker}")


# ---------------------------------------------------------------------
# SECTION 9: MAIN PROGRAM
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="HMM POS Tagger using the Viterbi algorithm."
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="After evaluation, allow tagging sentences typed by the user.",
    )
    args = parser.parse_args()

    print("=" * 65)
    print("HMM POS TAGGER USING THE VITERBI ALGORITHM")
    print("=" * 65)

    # Preprocessing
    train_sentences = preprocess_data(TRAINING_DATA)
    test_sentences = preprocess_data(TEST_DATA)

    print("\nDATASET SUMMARY")
    print("-" * 40)
    print("Training sentences:", len(train_sentences))
    print("Testing sentences:", len(test_sentences))
    print("Training tokens:", sum(len(s) for s in train_sentences))
    print("Testing tokens:", sum(len(s) for s in test_sentences))

    # Train model
    model = HMMPOSTagger(alpha=ALPHA)
    model.train(train_sentences)
    print("\nHMM model trained successfully.")

    # Model information
    display_model_information(model)

    # Probability normalization checks
    print("\nMODEL VALIDATION")
    print("-" * 40)
    print(
        "Transition distributions normalized:",
        check_transition_normalization(model),
    )
    print(
        "Emission distributions normalized:",
        check_emission_normalization(model),
    )

    # Evaluation
    print("\nTEST SET PREDICTIONS")
    print("=" * 65)
    results = evaluate_model(model, test_sentences)

    # Final results
    print("\nFINAL EVALUATION RESULTS")
    print("=" * 65)
    print("Total test sentences:", results["total_sentences"])
    print("Total test tokens:", results["total_tokens"])
    print("Correct HMM predictions:", results["correct_tokens"])
    print("Incorrect HMM predictions:", results["incorrect_tokens"])
    print(f"HMM token accuracy: {results['token_accuracy']:.2f}%")
    print(f"Baseline accuracy: {results['baseline_accuracy']:.2f}%")
    print(
        "Exact sentence accuracy: "
        f"{results['exact_sentence_accuracy']:.2f}%"
    )
    print(
        "Completely correct sentences: "
        f"{results['exact_correct_sentences']}/"
        f"{results['total_sentences']}"
    )

    if results["token_accuracy"] > results["baseline_accuracy"]:
        print("\nHMM performs better than the lexical baseline.")
    elif results["token_accuracy"] < results["baseline_accuracy"]:
        print("\nThe lexical baseline performs better on this test set.")
    else:
        print("\nBoth models have equal token accuracy.")

    # Unknown-word demonstration
    print("\nUNKNOWN-WORD TEST")
    print("-" * 40)
    tag_new_sentence(model, "the puppy runs")

    # Optional interactive mode
    if args.interactive:
        print("\nINTERACTIVE POS TAGGING")
        print("Type a sentence and press Enter.")
        print("Type 'quit' to exit.")

        while True:
            try:
                sentence = input("\nEnter sentence: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if sentence.lower() in {"quit", "exit"}:
                print("Exiting.")
                break

            tag_new_sentence(model, sentence)


if __name__ == "__main__":
    main()
