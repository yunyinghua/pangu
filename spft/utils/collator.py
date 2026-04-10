import torch
from typing import Any, Dict, List


class AUSAMDataCollatorForSeq2Seq:
    """
    Wrap HF DataCollatorForSeq2Seq:
    - Strip out raw text fields before padding to avoid tensorizing strings.
    - Preserve `sample_id` and re-attach it after padding.
    """

    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        sample_ids = None
        if "sample_id" in features[0]:
            sample_ids = [f.pop("sample_id", None) for f in features]

        cleaned_features: List[Dict[str, Any]] = []
        for f in features:
            cleaned: Dict[str, Any] = {}
            for k, v in f.items():
                # skip pure strings or list of strings (raw text)
                if isinstance(v, str):
                    continue
                if isinstance(v, list) and v and isinstance(v[0], str):
                    continue
                cleaned[k] = v
            cleaned_features.append(cleaned)

        batch = self.base_collator(cleaned_features)

        if sample_ids is not None:
            batch["sample_id"] = torch.tensor(sample_ids, dtype=torch.long)

        return batch
