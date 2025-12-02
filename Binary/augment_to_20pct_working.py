#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time
import random
import logging
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------ Logging ----------------------------------

def setup_logger(verbosity: int = 1):
    level = logging.INFO if verbosity == 1 else logging.DEBUG if verbosity >= 2 else logging.WARNING
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(message)s",
        level=level,
        datefmt="%H:%M:%S"
    )


# --------------------------- LLM Providers --------------------------------

class LLMProviderBase:
    def generate(self, items: List[Dict[str, str]], per_pos: int) -> List[List[Dict[str, str]]]:
        """Given a list of dicts with 'title' and 'description', return a list of lists of augmented dicts.
        Outer list length == len(items); inner list length <= per_pos.
        Each augmented dict must have 'title' and 'description' fields."""
        raise NotImplementedError


class MockProvider(LLMProviderBase):
    """Rule-based, offline "augmentation" for testing without an LLM/API."""

    def __init__(self, seed: int = 1337):
        random.seed(seed)

    def _rewrite(self, title: str, description: str) -> Dict[str, str]:
        # Cheap paraphrase-ish transforms
        synonyms = {
            "improve": ["enhance", "refine", "polish", "upgrade"],
            "fix": ["resolve", "correct", "address"],
            "bug": ["issue", "defect", "problem"],
            "add": ["introduce", "include", "implement"],
            "feature": ["capability", "functionality"],
            "student": ["learner", "participant"],
            "project": ["task", "assignment", "effort"]
        }
        def repl(word: str):
            base = word.lower()
            if base in synonyms and random.random() < 0.8:
                return random.choice(synonyms[base])
            return word

        def mutate_text(txt: str) -> str:
            words = txt.split()
            words = [repl(w) for w in words]
            # Occasionally add a small prefix/suffix
            if random.random() < 0.25:
                words = ["[Small scope]"] + words
            if random.random() < 0.25:
                words += ["(suitable for coursework)"]
            return " ".join(words)

        return {
            "title": mutate_text(title),
            "description": mutate_text(description)
        }

    def generate(self, items: List[Dict[str, str]], per_pos: int) -> List[List[Dict[str, str]]]:
        out = []
        for it in items:
            variants = [self._rewrite(it["title"], it["description"]) for _ in range(per_pos)]
            out.append(variants)
        return out


class OpenAIChatProvider(LLMProviderBase):
    """OpenAI Chat Completions-based provider (requires OPENAI_API_KEY).
    Uses function/tool-calling to guarantee valid JSON, avoiding Invalid \escape.
    """

    def __init__(self, model: str = "gpt-4o-mini", max_retries: int = 5, sleep_base: float = 1.0,
                 system_prompt: Optional[str] = None, user_prompt_template: Optional[str] = None):
        try:
            import openai  # type: ignore
            self.openai = openai
        except Exception as e:
            logging.error("The 'openai' package is required for --provider openai. pip install openai")
            raise

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY env var is not set.")
        self.openai.api_key = api_key

        self.model = model
        self.max_retries = max_retries
        self.sleep_base = sleep_base

        # Prompts: keep it simple; tool forcing will ensure the return format anyway.
        self.system_prompt = system_prompt or (
            "You are a careful data augmentation assistant for a binary classifier. "
            "Rewrite GitHub issue titles and descriptions to create natural variations "
            "that keep the same intent and difficulty (still suitable for university student projects). "
            "Do not change scope, invent new constraints, or add complexity."
        )
        self.user_prompt_template = user_prompt_template or (
            "Rewrite the following GitHub issue into {per_pos} diverse paraphrases that preserve meaning, scope, and difficulty.\n\n"
            "TITLE:\n{title}\n\n"
            "DESCRIPTION:\n{description}\n\n"
            "Avoid code fences and markdown. Plain text only."
        )

    def _safe_json_extract(self, raw: str) -> Optional[List[Dict[str, str]]]:
        """
        Fallback parser for rare cases when tool-calling isn't used by the model.
        Tries to extract the first JSON array and parse it; also repairs stray backslashes.
        """
        import re
        # Try to grab the first [...] block
        m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if not m:
            return None
        snippet = m.group(0)

        # Repair unescaped backslashes that would cause Invalid \escape
        # Replace any backslash not part of a valid JSON escape sequence with a double backslash.
        snippet = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', snippet)

        try:
            arr = json.loads(snippet)
            cleaned = []
            for obj in arr:
                t = str(obj.get("title", "")).strip()
                d = str(obj.get("description", "")).strip()
                if t and d:
                    cleaned.append({"title": t, "description": d})
            return cleaned
        except Exception:
            return None

    def _call_openai_variants(self, title: str, description: str, per_pos: int) -> List[Dict[str, str]]:
        """
        Use tool/function-calling to force valid JSON.
        Schema is set so the model must return exactly per_pos variants.
        """
        # Build a per-call tool schema so min/maxItems match per_pos
        tool_schema = [{
            "type": "function",
            "function": {
                "name": "return_variants",
                "description": "Return the rewritten variants.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "variants": {
                            "type": "array",
                            "minItems": per_pos,
                            "maxItems": per_pos,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "description": {"type": "string"}
                                },
                                "required": ["title", "description"],
                                "additionalProperties": False
                            }
                        }
                    },
                    "required": ["variants"],
                    "additionalProperties": False
                }
            }
        }]

        prompt = self.user_prompt_template.format(
            title=title.strip(),
            description=description.strip(),
            per_pos=per_pos,
        )

        for attempt in range(self.max_retries):
            try:
                resp = self.openai.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                    tools=tool_schema,
                    tool_choice={"type": "function", "function": {"name": "return_variants"}},
                )

                msg = resp.choices[0].message

                # Prefer tool call (guaranteed JSON)
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        if tc.function and tc.function.name == "return_variants":
                            try:
                                args = json.loads(tc.function.arguments)
                                variants = args.get("variants", [])
                                cleaned = []
                                for obj in variants:
                                    t = str(obj.get("title", "")).strip()
                                    d = str(obj.get("description", "")).strip()
                                    if t and d:
                                        cleaned.append({"title": t, "description": d})
                                return cleaned
                            except Exception as e:
                                logging.warning(f"Tool-call JSON parse error: {e}. Falling back to content parser.")

                # Fallback: try to parse content if no tool call (rare)
                content = (msg.content or "").strip()
                parsed = self._safe_json_extract(content)
                if parsed:
                    return parsed

                # If we got here, try again with backoff
                raise RuntimeError("No usable tool_call or parsable JSON in content.")

            except Exception as e:
                wait = self.sleep_base * (2 ** attempt) + random.random()
                logging.warning(f"OpenAI API/tool call error: {e}. Retrying in {wait:.1f}s...")
                time.sleep(wait)

        # Give up for this item
        return []

    def generate(self, items: List[Dict[str, str]], per_pos: int) -> List[List[Dict[str, str]]]:
        results: List[List[Dict[str, str]]] = []
        for idx, it in enumerate(items):
            variants = self._call_openai_variants(it["title"], it["description"], per_pos=per_pos)
            # Trim excess (should already be exact per_pos)
            results.append(variants[:per_pos])
        return results


def build_provider(name: str, **kwargs) -> LLMProviderBase:
    name = name.lower()
    if name == "mock":
        return MockProvider(seed=kwargs.get("seed", 1337))
    elif name == "openai":
        return OpenAIChatProvider(
            model=kwargs.get("openai_model", "gpt-4o-mini"),
            max_retries=kwargs.get("max_retries", 5),
            sleep_base=kwargs.get("sleep_base", 1.0),
            system_prompt=kwargs.get("system_prompt", None),
            user_prompt_template=kwargs.get("user_prompt_template", None),
        )
    else:
        raise ValueError(f"Unknown provider: {name}")


# ------------------------- Similarity / Dedup -----------------------------

def _concat_text(row: Dict[str, str], text_cols: List[str]) -> str:
    """Join text columns with clear tags so LLM knows structure; here for dedup we just join."""
    return " | ".join([str(row.get(c, "")).strip() for c in text_cols])


def get_embeddings(texts: List[str],
                   embed_model: Optional[str] = None,
                   batch_size: int = 64) -> np.ndarray:
    """
    Return 2D array of embeddings. If sentence-transformers model is available and embed_model provided, use it.
    Otherwise fall back to TF-IDF vectors (works offline).
    """
    vectors: Optional[np.ndarray] = None
    if embed_model is not None:
        try:
            # Try sentence-transformers
            from sentence_transformers import SentenceTransformer  # type: ignore
            model = SentenceTransformer(embed_model)
            vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
            return np.asarray(vectors)
        except Exception as e:
            logging.warning(f"sentence-transformers path failed ({e}). Falling back to TF-IDF vectors.")
    # Fallback: TF-IDF (sparse) -> dense (not ideal but offline-friendly)
    tfidf = TfidfVectorizer(min_df=2, max_df=0.9, ngram_range=(1, 2))
    X = tfidf.fit_transform(texts)
    # L2 normalize rows
    from sklearn.preprocessing import normalize
    X = normalize(X)
    return X.toarray()


def filter_by_similarity(candidates: List[Dict[str, str]],
                         existing: List[Dict[str, str]],
                         text_cols: List[str],
                         embed_model: Optional[str],
                         dedup_sim: float,
                         batch_size: int = 64) -> List[Dict[str, str]]:
    """
    Remove candidates that are too similar to any existing items (cosine >= dedup_sim).
    - candidates: newly generated items (dicts with text cols)
    - existing: originals + already kept candidates
    """
    if not candidates:
        return []

    existing_texts = [_concat_text(x, text_cols) for x in existing]
    cand_texts = [_concat_text(x, text_cols) for x in candidates]

    # Compute embeddings in two batches for memory efficiency
    all_texts = existing_texts + cand_texts
    E = get_embeddings(all_texts, embed_model=embed_model, batch_size=batch_size)
    E_existing = E[:len(existing_texts)]
    E_cand = E[len(existing_texts):]

    # Compute cosine similarities against existing (batched)
    keep: List[Dict[str, str]] = []
    if E_existing.shape[0] == 0:
        # Nothing to compare against
        for i, c in enumerate(candidates):
            keep.append(c)
        return keep

    # Using matrix multiplication for efficient cosine since vectors already normalized
    sims = np.dot(E_cand, E_existing.T)  # shape: [num_cand, num_existing]

    for i, c in enumerate(candidates):
        max_sim = sims[i].max() if sims.shape[1] > 0 else 0.0
        if max_sim < dedup_sim:
            keep.append(c)
    return keep


# ------------------------------- Main -------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LLM-based augmentation for positive class targeting ~20%.")
    parser.add_argument("--in", dest="in_csv", required=True, help="Path to input training CSV")
    parser.add_argument("--out", dest="out_csv", required=True, help="Path to write augmented CSV")
    parser.add_argument("--text-cols", nargs="+", default=["title", "description"],
                        help="Text column names to augment (in order). Default: title description")
    parser.add_argument("--label-col", default="is_cup", help="Label column name (binary)")
    parser.add_argument("--positive-value", type=str, default="1",
                        help="Value in label-col that indicates positive class (default '1')")
    parser.add_argument("--per-pos", type=int, default=9, help="Number of variants per positive row")
    parser.add_argument("--max-pos", type=int, default=None,
                        help="Optionally cap how many positive rows to augment (randomly sampled)")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock",
                        help="LLM provider to use. 'mock' works offline. 'openai' requires OPENAI_API_KEY.")
    parser.add_argument("--openai-model", default="gpt-4o-mini", help="OpenAI model (if provider=openai)")

    parser.add_argument("--system-prompt", default=None, help="Optional custom system prompt (provider=openai)")
    parser.add_argument("--user-prompt-template", default=None,
                        help="Optional custom user prompt template with {title} {description} {per_pos}")

    parser.add_argument("--embed-model", default=None,
                        help="sentence-transformers model name for dedup (e.g. intfloat/e5-small-v2). "
                             "If omitted or unavailable, falls back to TF-IDF vectors.")
    parser.add_argument("--dedup-sim", type=float, default=0.85,
                        help="Cosine similarity threshold for dropping near-duplicates. Default 0.85")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    parser.add_argument("--verbosity", type=int, default=1, help="0=warn,1=info,2=debug")

    args = parser.parse_args()
    setup_logger(args.verbosity)
    random.seed(args.seed)
    np.random.seed(args.seed)

    in_path = args.in_csv
    out_path = args.out_csv
    text_cols = args.text_cols
    label_col = args.label_col
    positive_value = args.positive_value
    per_pos = args.per_pos

    if not os.path.exists(in_path):
        logging.error(f"Input CSV not found: {in_path}")
        sys.exit(1)

    df = pd.read_csv(in_path)
    for c in text_cols + [label_col]:
        if c not in df.columns:
            logging.error(f"Column '{c}' not found in CSV. Available: {list(df.columns)}")
            sys.exit(1)

    # Basic cleaning for text columns
    for c in text_cols:
        df[c] = df[c].fillna("").astype(str)

    # Identify positives
    pos_mask = df[label_col].astype(str) == str(positive_value)
    pos_df = df[pos_mask].copy()
    logging.info(f"Loaded {len(df)} rows. Positives: {pos_df.shape[0]} (label == {positive_value}).")

    if args.max_pos is not None and args.max_pos < len(pos_df):
        pos_df = pos_df.sample(n=args.max_pos, random_state=args.seed)
        logging.info(f"Subsampled positives to {len(pos_df)} rows via --max-pos.")

    # Build provider
    provider = build_provider(
        args.provider,
        seed=args.seed,
        openai_model=args.openai_model,
        system_prompt=args.system_prompt,
        user_prompt_template=args.user_prompt_template,
    )

    # Prepare items for generation
    items = [{"title": r[text_cols[0]], "description": r[text_cols[1]]} for _, r in pos_df.iterrows()]

    logging.info(f"Generating up to {per_pos} variants for each of {len(items)} positives using provider={args.provider}...")
    batches = provider.generate(items, per_pos=per_pos)
    assert len(batches) == len(items), "Provider must return one list per input item."

    # Flatten and attach metadata
    aug_rows: List[Dict[str, str]] = []
    for (src_idx, (_, src_row)), variants in zip(enumerate(pos_df.iterrows()), batches):
        for v_idx, v in enumerate(variants):
            new_row = {col: df[col].dtype.type() if col not in text_cols else "" for col in df.columns}
            # copy original row (except text cols overwrite with augmented text)
            for col in df.columns:
                if col not in text_cols:
                    new_row[col] = src_row[col]
            # overwrite text columns with augmented text
            new_row[text_cols[0]] = v["title"]
            if len(text_cols) > 1:
                new_row[text_cols[1]] = v["description"]
            # preserve label as positive
            new_row[label_col] = positive_value
            # Add augmentation markers
            new_row["augmented"] = True
            new_row["augmented_from_index"] = int(src_row.name)  # index from original df
            new_row["variant_idx"] = v_idx
            aug_rows.append(new_row)

    logging.info(f"Generated {len(aug_rows)} raw augmented rows (before dedup).")

    # Deduplicate against originals and among themselves
    if len(aug_rows) > 0:
        existing = [{c: str(r[c]) if c in text_cols else r[c] for c in text_cols} for _, r in df.iterrows()]
        # incrementally build a kept list (start with original rows)
        kept: List[Dict[str, str]] = []
        for r in aug_rows:
            kept = kept + [r]  # temporarily add, we will filter the new batch with function below

        # Filter with cosine sim against full original text pool + already approved augmented ones
        filtered: List[Dict[str, str]] = []
        existing_text_only = [{c: str(r[c]) if c in text_cols else r[c] for c in text_cols} for _, r in df.iterrows()]
        for r in aug_rows:
            candidate_list = [r]
            keepers = filter_by_similarity(candidate_list,
                                           existing_text_only + [{c: x[c] for c in text_cols} for x in filtered],
                                           text_cols=text_cols,
                                           embed_model=args.embed_model,
                                           dedup_sim=args.dedup_sim,
                                           batch_size=args.batch_size)
            if keepers:
                filtered.append(r)
        logging.info(f"Kept {len(filtered)} augmented rows after dedup (threshold={args.dedup_sim}).")
        aug_rows = filtered

    # Build final output DataFrame
    out_df = df.copy()
    # Ensure augmentation metadata columns exist in original for consistent schema
    if "augmented" not in out_df.columns:
        out_df["augmented"] = False
    if "augmented_from_index" not in out_df.columns:
        out_df["augmented_from_index"] = np.nan
    if "variant_idx" not in out_df.columns:
        out_df["variant_idx"] = np.nan

    if len(aug_rows) > 0:
        aug_df = pd.DataFrame(aug_rows)
        # ensure types
        aug_df["augmented"] = True
        out_df = pd.concat([out_df, aug_df], ignore_index=True)

    # Shuffle lightly to avoid blocks of augmented rows if you want (optional)
    out_df = out_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # Write output
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logging.info(f"Wrote augmented dataset to: {out_path}")
    logging.info(f"Final rows: {len(out_df)} (original {len(df)} + augmented {len(out_df)-len(df)})")


if __name__ == "__main__":
    main()


