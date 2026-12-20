"""Online suffix copy-lookup drafter and EMA break-even speculation governor."""

from collections import defaultdict, deque


class SuffixLookupIndex:
    """Lightweight online n-gram / suffix copy-lookup index over prompt + generated tokens.

    Maintains bounded recency lists keyed by trailing ``min_match``-grams so appends are
    O(1) amortized and lookups run in O(max_candidates * max_context) worst-case (typically
    O(1) for non-repeating spans). Drafts are always losslessly verified by the target LM.
    """

    def __init__(self, min_match=4, max_candidates=8, max_context=32):
        if min_match < 1:
            raise ValueError(f"min_match must be >= 1, got {min_match}")
        if max_candidates < 1:
            raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")
        self.min_match = min_match
        self.max_candidates = max_candidates
        self.max_context = max(min_match, max_context)
        self.tokens = []
        self._index = defaultdict(lambda: deque(maxlen=self.max_candidates))
        self.hits = 0
        self.tokens_drafted = 0

    def __len__(self):
        return len(self.tokens)

    def append(self, token):
        """Append one committed token and index the newly formed ``min_match``-gram."""
        tok = int(token)
        self.tokens.append(tok)
        n = len(self.tokens)
        if n >= self.min_match:
            key = tuple(self.tokens[n - self.min_match:n])
            # Store the index immediately following the matched n-gram (continuation start).
            self._index[key].append(n)

    def extend(self, tokens):
        """Append a sequence of committed tokens in order."""
        for tok in tokens:
            self.append(tok)

    def lookup(self, max_draft, min_draft=1):
        """Return ``(draft_tokens, match_len)`` for the longest recent suffix match, or ``(None, 0)``.

        Excludes the current tail position itself, requires at least ``min_draft`` continuation
        tokens strictly before the current end of ``self.tokens``, and only increments ``hits`` /
        ``tokens_drafted`` when a usable match meeting ``min_draft`` is returned.
        """
        if max_draft <= 0 or min_draft > max_draft:
            return None, 0
        n = len(self.tokens)
        if n < self.min_match + max(1, min_draft):
            return None, 0

        key = tuple(self.tokens[n - self.min_match:n])
        candidates = self._index.get(key)
        if not candidates:
            return None, 0

        best_pos = -1
        best_len = 0
        # Walk newest-first so ties prefer the most recent occurrence.
        for cont_start in reversed(candidates):
            # Must have at least min_draft real continuation tokens before the current end (n).
            if cont_start + max(1, min_draft) > n:
                continue
            match_len = self.min_match
            max_back = min(self.max_context, n, cont_start)
            while match_len < max_back:
                if self.tokens[n - 1 - match_len] != self.tokens[cont_start - 1 - match_len]:
                    break
                match_len += 1
            if match_len > best_len:
                best_len = match_len
                best_pos = cont_start
                if best_len >= self.max_context:
                    break

        if best_pos < 0:
            return None, 0

        # Cap continuation to tokens already observed prior to the current end (no self-copy loop).
        end = min(best_pos + max_draft, n)
        draft = self.tokens[best_pos:end]
        if len(draft) < min_draft or not draft:
            return None, 0
        self.hits += 1
        self.tokens_drafted += len(draft)
        return draft, best_len


class BreakEvenGovernor:
    """EMA break-even governor that bypasses drafting during low-acceptance stretches.

    Tracks the exponential moving average ``ema_tau`` of accepted tokens per draft verify
    step (including the bonus target token, so ``1 <= accepted_total <= verify_width``).
    When ``ema_tau < min_tau`` after ``warmup`` draft steps, it bypasses drafting for
    ``probe_interval`` single-token target steps before probing drafting again.
    """

    def __init__(self, alpha=0.2, min_tau=1.5, warmup=8, probe_interval=8):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        if probe_interval < 1:
            raise ValueError(f"probe_interval must be >= 1, got {probe_interval}")
        self.alpha = float(alpha)
        self.min_tau = float(min_tau)
        self.warmup = int(warmup)
        self.probe_interval = int(probe_interval)
        self.ema_tau = None
        self.draft_steps = 0
        self.bypass_steps = 0
        self._bypass_streak = 0
        self._bypassing = False

    @property
    def bypassing(self):
        return self._bypassing

    def should_draft(self):
        """Return True if this step should run speculative drafting, False for M=1 bypass."""
        if not self._bypassing:
            return True
        return self._bypass_streak >= self.probe_interval

    def record_draft_step(self, accepted_total):
        """Update EMA with the number of committed tokens (draft matches + 1 target token)."""
        val = float(accepted_total)
        if self.ema_tau is None:
            self.ema_tau = val
        else:
            self.ema_tau = (1.0 - self.alpha) * self.ema_tau + self.alpha * val
        self.draft_steps += 1
        self._bypass_streak = 0
        if self.draft_steps >= self.warmup and self.ema_tau < self.min_tau:
            self._bypassing = True
        else:
            self._bypassing = False

    def record_bypass_step(self):
        """Record one single-token target-only bypass step."""
        self.bypass_steps += 1
        self._bypass_streak += 1
