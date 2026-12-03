"""Favor a repository continuation only after its token prefix matches the active completion."""
from collections import Counter, defaultdict


class UsageCache:
    def __init__(self, fragments, cursor):
        self.cursor = tuple(cursor[-16:])
        self.fragments = [tuple(x) for x in fragments if len(x)>4]
        self.sites = defaultdict(list)
        for idx, seq in enumerate(self.fragments):
            for end in range(3,len(seq)):
                self.sites[seq[end-3:end]].append((idx,end))

    def predict(self, emitted):
        hist = (self.cursor + tuple(emitted[-16:]))[-16:]
        sites = self.sites.get(hist[-3:], ())
        if len(sites)>160:
            return None
        votes = Counter()
        longest = 3
        for idx, end in sites:
            seq=self.fragments[idx]
            match=3
            while match < min(len(hist),end) and seq[end-match-1]==hist[-match-1]:
                match+=1
            if match > longest:
                longest=match
                votes.clear()
            if match==longest:
                votes[seq[end]]+=1
        if longest < 5 or not votes:
            return None
        token,count=votes.most_common(1)[0]
        agreement=count/sum(votes.values())
        if agreement < .75 or (longest<8 and count<2):
            return None
        return token, min(3.2, .34*(longest-3)) * agreement


from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class UsagePrior(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        info=(params.extra_args or {}).get("usage")
        if not info:
            return None
        cache=UsageCache(info["fragments"],info["cursor"])

        def apply(emitted, logits):
            prediction=cache.predict(emitted)
            if prediction is not None:
                token, bonus=prediction
                logits[token]+=bonus
            return logits
        return apply
