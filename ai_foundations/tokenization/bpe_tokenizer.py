# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Defines a class that implements a Byte Pair Encoding Tokenizer."""

import collections
import heapq
import itertools
import pickle
import string
from typing import List, Optional, Set, Tuple
from urllib import request

import tqdm

Counter = collections.Counter
_MAX_WORD_CACHE_SIZE = 16384


class BPEWordTokenizer:
  """A Byte Pair Encoding (BPE) based subword tokenizer.

  This class supports encoding and decoding text to subword tokens using BPE.
  It can learn merge rules from a corpus or be initialized with a pre-built
  vocabulary.

  Attributes:
    vocabulary: List of subword tokens including special tokens.
    vocabulary_size: Total number of tokens in vocabulary.
    token_to_index: Mapping from tokens to indices.
    index_to_token: Mapping from indices to tokens.
    merges: List of byte pair merges learned during training.
    pad_token_id: Index of the padding token.
    unknown_token_id: Index of the unknown token.
    tokenized_corpus: Cached tokenized corpus after BPE training.
  """

  UNKNOWN_TOKEN = "<UNK>"
  PAD_TOKEN = "<PAD>"
  END_WORD = "</w>"
  CLS = "<CLS>"
  SEP = "<SEP>"
  start_of_turn = "<start_of_turn>"
  end_of_turn = "<end_of_turn>"
  newline = "\n"

  def __init__(
      self,
      texts: List[str] | str,
      vocabulary: Optional[List[str]] = None,
      num_merges: int = 100,
  ):
    """Initializes the BPEWordTokenizer.

    If no vocabulary is specified, it extracts the unique tokens from the
    text corpus and learns the BPE merges.

    Args:
      texts: A list of strings or a string representing the text corpus.
      vocabulary: Optional list of strings with unique tokens.
      num_merges: Defines the how many rounds of merges should be performed when
        learning the BPE merges.
    """

    # Normalize to list of strings.
    if isinstance(texts, str):
      texts = [texts]

    if vocabulary is None:
      # Learn BPE merges and derive vocabulary from tokenized corpus.
      self.merges, vocabulary_set = self._learn_bpe(
          texts, num_merges
      )

      # Ensure that basic alphanumeric characters are always included in the
      # vocabulary.
      required_chars = set(
          string.ascii_lowercase + string.ascii_uppercase + string.digits
      )

      vocabulary_set.update(required_chars)

      # Add special tokens to the vocabulary.
      self.vocabulary = (
          [self.PAD_TOKEN]
          + sorted(vocabulary_set)
          + [self.UNKNOWN_TOKEN]
          + [self.CLS]
          + [self.SEP]
          + [self.start_of_turn]
          + [self.end_of_turn]
          + [self.newline]
      )

    else:
      self.vocabulary = vocabulary
      self.merges = []  # Skip merge logic when a vocabulary is provided.

    # Build mappings and set IDs of special tokens.
    self.vocabulary_size = len(self.vocabulary)
    self.token_to_index = {tok: i for i, tok in enumerate(self.vocabulary)}
    self.index_to_token = {i: tok for i, tok in enumerate(self.vocabulary)}
    self.pad_token_id = self.token_to_index[self.PAD_TOKEN]
    self.unknown_token_id = self.token_to_index[self.UNKNOWN_TOKEN]

  def _get_merge_ranks(self) -> dict[Tuple[str, str], int]:
    """Returns a cached mapping from merge pairs to their priority rank.

    The cache is lazily initialized and invalidated if `self.merges` is replaced
    or changes length, keeping pickled instances loaded via `from_url` safe.
    """
    merges = self.merges
    merges_len = len(merges)
    cached_ranks = getattr(self, "_merge_ranks", None)
    if (
        cached_ranks is None
        or getattr(self, "_merge_ranks_len", -1) != merges_len
        or getattr(self, "_merge_ranks_source", None) is not merges
    ):
      cached_ranks = {}
      for rank, pair in enumerate(merges):
        if pair not in cached_ranks:
          cached_ranks[pair] = rank
      self._merge_ranks = cached_ranks
      self._merge_ranks_len = merges_len
      self._merge_ranks_source = merges
      self._word_cache = {}
    return cached_ranks

  def _apply_merges_to_word(
      self, word: str, merge_ranks: dict[Tuple[str, str], int]
  ) -> List[str]:
    """Applies learned BPE merges to a single word using merge priority ranks.

    Repeatedly merges the lowest-rank adjacent pair present in the word, which
    produces the exact same result as scanning all merges sequentially in
    `O(word_len^2)` instead of `O(num_merges * word_len)`.
    """
    word_tokens = list(word)
    word_tokens.append(self.END_WORD)
    if not merge_ranks or len(word_tokens) < 2:
      return word_tokens

    get_rank = merge_ranks.get
    while len(word_tokens) > 1:
      best_rank = None
      best_pair = None
      best_idx = 0
      limit = len(word_tokens) - 1
      for i in range(limit):
        pair = (word_tokens[i], word_tokens[i + 1])
        rank = get_rank(pair)
        if rank is not None and (best_rank is None or rank < best_rank):
          best_rank = rank
          best_pair = pair
          best_idx = i
      if best_pair is None:
        break

      first, second = best_pair
      merged_symbol = first + second
      new_word = word_tokens[:best_idx]
      i = best_idx
      n = len(word_tokens)
      while i < n:
        if i < limit and word_tokens[i] == first and word_tokens[i + 1] == second:
          new_word.append(merged_symbol)
          i += 2
        else:
          new_word.append(word_tokens[i])
          i += 1
      word_tokens = new_word
    return word_tokens

  def _split_word_cached(
      self,
      word: str,
      merge_ranks: dict[Tuple[str, str], int],
      word_cache: dict[str, List[str]],
  ) -> List[str]:
    """Splits a single word using learned merges with a bounded cache."""
    cached = word_cache.get(word)
    if cached is not None:
      return cached
    subwords = self._apply_merges_to_word(word, merge_ranks)
    if len(word_cache) < _MAX_WORD_CACHE_SIZE:
      word_cache[word] = subwords
    return subwords

  def _split_text(self, text: str) -> List[str]:
    """Split a string into subword tokens using learned BPE merges.

    Args:
      text: String to split into subword tokens.

    Returns:
      List of subword tokens that together form the original text.
    """
    merge_ranks = self._get_merge_ranks()
    word_cache = self._word_cache
    tokens = []
    extend = tokens.extend
    split_word = self._split_word_cached
    for word in text.strip().split():
      extend(split_word(word, merge_ranks, word_cache))
    return tokens

  def join_text(self, tokens: List[str]) -> str:
    """Join subword tokens into full string, preserving word boundaries.

    Args:
      tokens: List of subword tokens to be joined.

    Returns:
      String obtained from joining the subword tokens.
    """
    end_word = self.END_WORD
    words = []
    current_word = []
    for token in tokens:
      # Check whether token ends with a word boundary marker.
      if token.endswith(end_word):
        current_word.append(token.replace(end_word, ""))
        words.append("".join(current_word))
        current_word = []
      else:
        current_word.append(token)
    if current_word:
      words.append("".join(current_word))
    return " ".join(words).strip()

  def encode(self, text: str) -> List[int]:
    """Encode a string into list of token indices.

    Args:
      text: Input text.

    Returns:
      List of integers corresponding to tokens.
    """
    get_id = self.token_to_index.get
    unknown_id = self.unknown_token_id
    return [get_id(token, unknown_id) for token in self._split_text(text)]

  def decode(self, token_ids: int | List[int]) -> str:
    """Decode list of token IDs back to original text.

    Args:
      token_ids: Single index or list of token IDs.

    Returns:
      Decoded text string.
    """
    # Covert to list if a single token index is specified.
    if isinstance(token_ids, int):
      token_ids = [token_ids]

    get_token = self.index_to_token.get
    default_token = self.UNKNOWN_TOKEN + self.END_WORD
    return self.join_text(
        [get_token(token_id, default_token) for token_id in token_ids]
    )

  def _get_pair_frequencies(
      self, corpus: List[List[str]]
  ) -> Counter[Tuple[str, str]]:
    """Count all adjacent token pairs in corpus.

    Args:
      corpus: A list of lists of strings representing subword tokens.

    Returns:
      Counter mapping adjacent pairs of subword tokens to their frequencies.
    """
    pairs = Counter()
    update = pairs.update
    pairwise = itertools.pairwise
    for word in corpus:
      if len(word) >= 2:
        update(pairwise(word))
    return pairs

  def _merge_pairs_in_word(
      self, word: List[str], pair_to_merge: Tuple[str, str]
  ) -> List[str]:
    """Merge all occurrences of a token pair inside a word.

    Args:
      word: A list of subword tokens representing one space separated word.
      pair_to_merge: A pair of two subword tokens that should be merged into one
        subword token.

    Returns:
      New list of subword tokens representing the word after applying the merge.
    """
    n = len(word)
    if n < 2:
      return word

    first, second = pair_to_merge
    limit = n - 1
    try:
      idx = word.index(first, 0, limit)
    except ValueError:
      return word

    while word[idx + 1] != second:
      try:
        idx = word.index(first, idx + 1, limit)
      except ValueError:
        return word

    merged_symbol = first + second
    new_word = word[:idx]
    i = idx
    while i < n:
      if i < limit and word[i] == first and word[i + 1] == second:
        new_word.append(merged_symbol)
        i += 2
      else:
        new_word.append(word[i])
        i += 1
    return new_word

  @staticmethod
  def _find_first_pair_pos(
      pair: Tuple[str, str],
      unique_words: List[List[str]],
      word_indices: set[int],
  ) -> Tuple[int, int] | None:
    """Finds the earliest (word_idx, token_offset) for a pair in the corpus."""
    first, second = pair
    stale: list[int] = []
    found_pos: Tuple[int, int] | None = None
    for w_idx in sorted(word_indices):
      word = unique_words[w_idx]
      limit = len(word) - 1
      if limit < 1:
        stale.append(w_idx)
        continue
      idx = 0
      try:
        pos = word.index(first, idx, limit)
      except ValueError:
        stale.append(w_idx)
        continue
      while word[pos + 1] != second:
        try:
          pos = word.index(first, pos + 1, limit)
        except ValueError:
          pos = -1
          break
      if pos >= 0:
        found_pos = (w_idx, pos)
        break
      stale.append(w_idx)
    if stale:
      for w_idx in stale:
        word_indices.discard(w_idx)
    return found_pos

  def _run_incremental_bpe(
      self,
      unique_words: List[List[str]],
      word_freqs: List[int],
      num_merges: int,
      merges: List[Tuple[str, str]],
      vocabulary: Set[str],
      postfix_vocab_size: bool = True,
  ) -> None:
    """Runs BPE merges incrementally over unique words using a max-heap.

    Maintains pair frequencies, an inverted index from pair to unique word
    indices, and each pair's earliest `(word_idx, token_offset)` occurrence to
    preserve exact FIFO tie-breaking matching a full left-to-right corpus scan.
    Updates `unique_words`, `merges`, and `vocabulary` in place.
    """
    if num_merges <= 0 or not unique_words:
      return

    pair_freqs: dict[Tuple[str, str], int] = {}
    pair_first_pos: dict[Tuple[str, str], Tuple[int, int]] = {}
    pair_to_words: dict[Tuple[str, str], set[int]] = {}
    pairwise = itertools.pairwise

    for w_idx, word in enumerate(unique_words):
      if len(word) < 2:
        continue
      wf = word_freqs[w_idx]
      for offset, pair in enumerate(pairwise(word)):
        if pair in pair_freqs:
          pair_freqs[pair] += wf
          pair_to_words[pair].add(w_idx)
        else:
          pair_freqs[pair] = wf
          pair_first_pos[pair] = (w_idx, offset)
          pair_to_words[pair] = {w_idx}

    heap = [
        (-freq, pos[0], pos[1], pair)
        for pair, freq in pair_freqs.items()
        if (pos := pair_first_pos[pair]) is not None
    ]
    heapq.heapify(heap)
    heappop = heapq.heappop
    heappush = heapq.heappush
    merge_word = self._merge_pairs_in_word
    find_first_pos = self._find_first_pair_pos

    for _ in (pbar := tqdm.tqdm(range(num_merges), unit="merges")):
      most_freq_pair = None
      while heap:
        neg_freq, w_i, c_i, candidate = heappop(heap)
        current_freq = pair_freqs.get(candidate)
        if (
            current_freq is not None
            and -neg_freq == current_freq
            and pair_first_pos.get(candidate) == (w_i, c_i)
        ):
          if current_freq >= 1:
            most_freq_pair = candidate
          break

      if most_freq_pair is None:
        break

      merges.append(most_freq_pair)
      affected_indices = pair_to_words.pop(most_freq_pair, ())
      changed_pairs: set[Tuple[str, str]] = set()
      needs_pos_refresh: set[Tuple[str, str]] = set()

      for w_idx in sorted(affected_indices):
        word = unique_words[w_idx]
        new_word = merge_word(word, most_freq_pair)
        if new_word is word:
          continue

        wf = word_freqs[w_idx]
        for pair in pairwise(word):
          new_freq = pair_freqs.get(pair, 0) - wf
          if new_freq <= 0:
            pair_freqs.pop(pair, None)
            pair_first_pos.pop(pair, None)
            pair_to_words.pop(pair, None)
          else:
            pair_freqs[pair] = new_freq
            first_pos = pair_first_pos.get(pair)
            if first_pos is not None and w_idx == first_pos[0]:
              needs_pos_refresh.add(pair)
          changed_pairs.add(pair)

        unique_words[w_idx] = new_word

        for offset, pair in enumerate(pairwise(new_word)):
          if pair in pair_freqs:
            pair_freqs[pair] += wf
            pair_to_words[pair].add(w_idx)
            first_pos = pair_first_pos.get(pair)
            if first_pos is None or w_idx <= first_pos[0]:
              needs_pos_refresh.add(pair)
          else:
            pair_freqs[pair] = wf
            pair_first_pos[pair] = (w_idx, offset)
            pair_to_words[pair] = {w_idx}
            needs_pos_refresh.discard(pair)
          changed_pairs.add(pair)

      for pair in changed_pairs:
        freq = pair_freqs.get(pair)
        if not freq:
          continue
        if pair in needs_pos_refresh:
          pos = find_first_pos(pair, unique_words, pair_to_words[pair])
          if pos is None:
            pair_freqs.pop(pair, None)
            pair_first_pos.pop(pair, None)
            pair_to_words.pop(pair, None)
            continue
          pair_first_pos[pair] = pos
        else:
          pos = pair_first_pos[pair]
        heappush(heap, (-freq, pos[0], pos[1], pair))

      vocabulary.add(most_freq_pair[0] + most_freq_pair[1])
      if postfix_vocab_size:
        pbar.set_postfix(vocabulary_size=f"{len(vocabulary):,}")
      else:
        pbar.set_postfix(num_merges=f"{len(merges):,}")

  def _learn_bpe(
      self, corpus: List[str], num_merges: int
  ) -> Tuple[List[Tuple[str, str]], Set[str]]:
    """Learn BPE merges from a corpus of texts.

    Args:
      corpus: List of input texts.
      num_merges: Number of merge operations to perform.

    Returns:
      merges: List of merges in order they are learned to be performed.
      vocabulary_set: Set of subword tokens after performing all merges.
    """
    word_to_idx: dict[str, int] = {}
    unique_words: List[List[str]] = []
    word_freqs: List[int] = []
    vocabulary = {self.END_WORD}
    end_word = self.END_WORD

    for paragraph in corpus:
      for word in paragraph.strip().split():
        w_idx = word_to_idx.get(word)
        if w_idx is None:
          word_to_idx[word] = len(unique_words)
          tokens = list(word)
          tokens.append(end_word)
          unique_words.append(tokens)
          word_freqs.append(1)
          vocabulary.update(word)
        else:
          word_freqs[w_idx] += 1

    merges: List[Tuple[str, str]] = []
    self._run_incremental_bpe(
        unique_words=unique_words,
        word_freqs=word_freqs,
        num_merges=num_merges,
        merges=merges,
        vocabulary=vocabulary,
        postfix_vocab_size=True,
    )
    return merges, vocabulary

  @classmethod
  def from_url(cls, url: str) -> "BPEWordTokenizer":
    """Loads a pickled tokenizer from a url.

    Args:
      url: The URL where the pickled tokenizer is stored.

    Returns:
      An instance of BPEWordTokenizer intialized with the vocabulary and merge
        rules of the original tokenizer.
    """
    with request.urlopen(url) as response:
      tokenizer = pickle.load(response)
    print(
        "Loaded pretrained tokenizer with vocabulary size"
        f" {tokenizer.vocabulary_size:,}."
    )
    return tokenizer
