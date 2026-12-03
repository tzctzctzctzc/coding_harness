"""Apply a bounded repository prior to the first member identifier."""
from collections import defaultdict

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class MemberPrior(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        paths = (params.extra_args or {}).get('member_paths')
        if not paths:
            return None
        complete = {tuple(path) for path, _ in paths}
        bonus = defaultdict(dict)
        for path, weight in paths:
            for offset, token in enumerate(path):
                prefix = tuple(path[:offset])
                if prefix in complete:
                    break
                bonus[prefix][token] = max(bonus[prefix].get(token, 0.), weight if not offset else min(1., weight))
        return MemberTokens(bonus)


class MemberTokens:
    def __init__(self, bonus):
        self.bonus = {prefix: (tuple(routes), tuple(routes.values())) for prefix, routes in bonus.items()}

    def __call__(self, output_ids, logits):
        if len(output_ids) > 6:
            return logits
        decision = self.bonus.get(tuple(output_ids))
        if decision:
            tokens, weights = decision
            logits[list(tokens)] += logits.new_tensor(weights)
        return logits
