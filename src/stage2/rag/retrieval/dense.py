import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ..files import CACHE
from . import check, rank, unpack


class Dense:
    def __init__(self, spec, batch=32):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for dense evaluation")
        self.spec, self.batch = spec, batch
        path = CACHE / spec["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            path, local_files_only=True, dtype=torch.float16, weights_only=True
        ).eval().to("cuda")
        if self.model.config.hidden_size != spec["dimension"]:
            raise ValueError("Unexpected embedding dimension")

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if tokens["input_ids"].shape[1] > self.spec["limit"]:
            raise ValueError("Input exceeds model limit")
        tokens = tokens.to("cuda")
        hidden = self.model(**tokens).last_hidden_state.float()
        if self.spec["pooling"] == "mean":
            mask = tokens["attention_mask"].unsqueeze(-1)
            vectors = (hidden * mask).sum(1) / mask.sum(1)
        else:
            vectors = hidden[:, 0]
        return F.normalize(vectors, dim=1)

    def build(self, documents):
        self.ids, texts = unpack(documents)
        key = json.dumps([self.spec, texts, self.batch, torch.__version__, "fp16-v1"],
                         sort_keys=True).encode()
        path = CACHE / (hashlib.sha256(key).hexdigest() + ".npy")
        self.cache_hit = path.exists()
        if self.cache_hit:
            array = np.load(path, allow_pickle=False)
        else:
            array = np.vstack([self.encode(texts[i:i+self.batch]).cpu().numpy()
                               for i in range(0, len(texts), self.batch)])
            np.save(path, array)
        if array.shape != (len(texts), self.spec["dimension"]) or not np.isfinite(array).all():
            raise ValueError("Invalid cached embeddings")
        self.index = torch.from_numpy(array).to("cuda")
        self.index_bytes = array.nbytes

    def search(self, query, top_k=10):
        check(query, top_k)
        q = self.encode([self.spec["query_prefix"] + query])
        scores = (self.index @ q.T).flatten().cpu().numpy()
        return rank(self.ids, scores, top_k)
