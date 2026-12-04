import json
import os
import random
from typing import List, Dict, Tuple, Any, Optional

import numpy as np
import requests
from openai import OpenAI

from compiler import ConstraintCompiler
from evo import Sampler
from shared import SceneGraph, tensor_to_graph_json
import logging

from .individual import ConstraintSet


log = logging.getLogger(__name__)


class RandomSampler(Sampler):

    def __init__(self, unary_preds, binary_preds, operators, compiler, max_depth=3, init_number_constraints=1):
        super().__init__()
        self.unary_preds = unary_preds
        self.binary_preds = binary_preds
        self.operators = operators
        self.category_value_map = compiler.category_value_map
        self.max_depth = max_depth
        self.init_number_constraints = init_number_constraints
        log.info(f"Operators: {operators}")

    @staticmethod
    def sample_random_constraint(
        unary_preds, binary_preds, operators, category_value_map, max_depth=3
    ):
        """
        Returns a single random MLN constraint string, e.g.
          "forall x a_bird(x)=True -> likes(x,y)=False"
        with a randomly chosen depth between 1 and max_depth inclusive.

        Args:
          unary_preds: list of names for unary predicates, e.g. ["a_bird","has_wings"]
          binary_preds: list of names for binary predicates, e.g. ["likes","connected"]
          category_value_map: dict mapping each predicate name to a dict of allowed values, e.g.
            { "a_bird":{"True":..., "False":...}, "likes":{"0":...,"1":...}, … }
          max_depth: maximum Boolean‐nesting depth (must be >=1)

        Returns:
          A string like "exists x has_wings(x)=False"
          or    "forall x forall y R(x,y)=0 and A(x)=True"
        """

        def _sample_atomic():
            # flip a coin weighted by counts to pick unary vs binary
            total = len(unary_preds) + len(binary_preds)
            if random.random() < len(unary_preds) / total:
                p = random.choice(unary_preds)
                v = random.choice(list(category_value_map[p].keys()))
                return f"{p}(x)={v}"
            else:
                p = random.choice(binary_preds)
                v = random.choice(list(category_value_map[p].keys()))
                return f"{p}(x,y)={v}"

        def _build_expr(depth):
            if depth <= 1:
                return _sample_atomic()
            # pick two sub‐depths that sum up (each at least 1, less than depth)
            # this ensures overall nesting = depth
            left_d = random.randint(1, depth - 1)
            right_d = depth - left_d
            left = _build_expr(left_d)
            right = _build_expr(right_d)
            op = random.choice(operators)
            return f"{left} {op} {right}"

        # 1) choose a random depth
        d = random.randint(1, max_depth)
        # 2) build the boolean expression
        expr = _build_expr(d)

        # 3) choose quantifiers by checking if y appears
        quants = ["exists", "forall"]
        if "(x,y)" in expr:
            q1, q2 = random.choices(quants, k=2)
            return f"{q1} x {q2} y {expr}"
        else:
            q = random.choice(quants)
            return f"{q} x {expr}"

    def sample_conditional_constraint(self, existing: ConstraintSet) -> str:
        """
        Note: this does not actually condition on existing but samples uniformly
        """
        constraint = self.sample_random_constraint(
            unary_preds=self.unary_preds,
            binary_preds=self.binary_preds,
            operators=self.operators,
            category_value_map=self.category_value_map,
            max_depth=self.max_depth,
        )
        return  constraint

    def sample(self, *args, **kwargs) -> ConstraintSet:
        """
        generates a new constraint based on the list of existing constraints
        """

        constraints: List[str] = []

        for i in range(self.init_number_constraints):
            constraint = self.sample_random_constraint(
                unary_preds=self.unary_preds,
                binary_preds=self.binary_preds,
                operators=self.operators,
                category_value_map=self.category_value_map,
                max_depth=self.max_depth,
            )
            constraints.append(constraint)

        return ConstraintSet(constraints=constraints)


class LLMSampler(Sampler):
    def __init__(
        self,
        unary_predicates,
        binary_predicates,
        operators: List[str],
        compiler: ConstraintCompiler,
        system_prompt,
        user_prompt_template,
        model="llama3.1:70b",
        temperature=0.4,
        examples_file: str = None,
        n_examples: int = 4,
        sample_attempts: int = 10,
        init_number_constraints = 5,
        think: Optional[bool] = None,
        batch_sampling: bool = False,
        batch_system_prompt: Optional[str] = None,
        batch_user_prompt_template: Optional[str] = None,
        vllm_url: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.node_channels = unary_predicates
        self.edge_channels = binary_predicates
        self.unary_predicates = {
            k: compiler.category_value_map[k] for k in self.node_channels
        }
        self.binary_predicates = {
            k: compiler.category_value_map[k] for k in self.edge_channels
        }

        self.operators = operators
        self.compiler = compiler
        self.client = LLMSampler.make_client("ollama")
        self.model = model
        self.temperature = temperature
        # Hybrid-reasoning models (e.g. Qwen3.x) burn 10-100x latency on an
        # internal <think> pass unless explicitly disabled. Ollama's OpenAI-compat
        # endpoint (/v1/chat/completions) does NOT honor "think" reliably; only the
        # native /api/chat endpoint does. When think is not None, call_once routes
        # through the native endpoint instead of the openai client. Measured on
        # qwen3.6:27b: real sampling prompt 208s (thinking on) -> 5.5s (native, think=False).
        self.think = think
        self.ollama_native_chat_url = str(self.client.base_url).rstrip("/").removesuffix("/v1") + "/api/chat"
        # vLLM (OpenAI-compatible server at vllm_url, e.g. http://127.0.0.1:8003/v1) honours
        # thinking through the chat template, so it needs no native endpoint.
        self.extra_body = None
        if vllm_url:
            self.client = OpenAI(base_url=vllm_url, api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
            self.ollama_native_chat_url = None
            if think is not None:
                self.extra_body = {"chat_template_kwargs": {"enable_thinking": bool(think)}}
            log.info(f"Using vLLM at {vllm_url}, model {model}")
        self.system_prompt_template = system_prompt
        self.user_prompt_template = user_prompt_template
        self.sample_attempts = sample_attempts
        self.n_examples = n_examples
        self.init_number_constraints = init_number_constraints

        self.batch_sampling = batch_sampling
        if batch_sampling and (batch_system_prompt is None or batch_user_prompt_template is None):
            raise ValueError(
                "batch_sampling=True requires both batch_system_prompt and "
                "batch_user_prompt_template to be configured."
            )
        self.batch_system_prompt_template = batch_system_prompt
        self.batch_user_prompt_template = batch_user_prompt_template

        if examples_file:
            log.debug(f"Sampler: Reading examples from {examples_file}")
            self.examples = SceneGraph.load(examples_file)
        else:
            self.examples = None

    def _sample_examples(self, num: int) -> List[str]:
        indices = np.random.choice(len(self.examples), size=num)

        gs = self.examples.graph[indices]
        ps = self.examples.present[indices]

        strings = []

        for t, p in zip(gs, ps):
            s = tensor_to_graph_json(
                t,
                p,
                self.compiler.category_value_map,
                node_channels=self.node_channels,
                edge_channels=self.edge_channels,
            )
            strings.append(json.dumps(s))  # , indent=4

        return strings

    def sample_conditional_constraint(self, existing: ConstraintSet) -> str:
        constraints = existing.constraints

        # log.info(f"Operators: {self.operators}")
        state = {
            "unary_predicates": self.unary_predicates,
            "relations": self.binary_predicates,
            "operators": self.operators,
            "constraints": [{"text": str(c)} for c in constraints],
            "notes": "",
            "provider": "ollama",
            "model": self.model,
        }

        if self.examples is not None:
            example_block = self._sample_examples(self.n_examples)
        else:
            example_block = None

        user_prompt = self.build_user_prompt(
            props=state["unary_predicates"],
            ops=state["operators"],
            relations=state["relations"],
            existing=state["constraints"],
            examples=example_block,
        )

        log.debug(user_prompt)

        success = False
        for _ in range(self.sample_attempts):
            try:
                obj = LLMSampler.call_once(
                    client=self.client,
                    model=self.model,
                    system_prompt=self.system_prompt_template,
                    user_prompt=user_prompt,
                    temperature=self.temperature,
                    seed=random.randint(0, 10000),  # vary per iter
                    think=self.think,
                    native_chat_url=self.ollama_native_chat_url,
                    extra_body=self.extra_body,
                )
            except Exception as e:
                log.error(f"LLM Sampler error: {e}")
                continue

            try:
                c = obj.get("constraint", {})
                text = str(c.get("text", "")).strip()
                _ = self.compiler.compile(text)
            except Exception as e:
                log.debug(f"Could not parse constraint '{text}': {e}")
                continue

            success = True
            break

        if not success:
            log.error(f"No valid new constraint produced. Using Random Sampler.")
            return None

        log.debug(f"Constraint sampled: {text}")
        return text

    def sample(self, **kwargs) -> ConstraintSet:
        if self.batch_sampling:
            constraints = self.sample_constraint_batch(self.init_number_constraints)
            return ConstraintSet(constraints=constraints)

        constraints = []

        for i in range(self.init_number_constraints):
            constraint = self.sample_conditional_constraint(ConstraintSet(constraints))
            constraints.append(constraint)

        return ConstraintSet(constraints=constraints)

    def sample_constraint_batch(self, n: int) -> List[str]:
        """
        Requests a whole batch of n new constraints from a single LLM call
        (using batch_system_prompt/batch_user_prompt_template), instead of the
        one-call-per-constraint loop in sample(). Retries up to sample_attempts
        times, keeping whatever valid (compilable, non-duplicate) constraints
        each attempt returns, until n are collected or attempts run out.
        """
        if self.examples is not None:
            example_block = self._sample_examples(self.n_examples)
        else:
            example_block = None

        user_prompt = self.build_batch_user_prompt(
            props=self.unary_predicates,
            ops=self.operators,
            relations=self.binary_predicates,
            n=n,
            examples=example_block,
        )

        log.debug(user_prompt)

        collected: List[str] = []
        seen = set()

        for _ in range(self.sample_attempts):
            if len(collected) >= n:
                break

            try:
                obj = LLMSampler.call_once(
                    client=self.client,
                    model=self.model,
                    system_prompt=self.batch_system_prompt_template.format(n=n),
                    user_prompt=user_prompt,
                    temperature=self.temperature,
                    seed=random.randint(0, 10000),
                    think=self.think,
                    native_chat_url=self.ollama_native_chat_url,
                    extra_body=self.extra_body,
                )
            except Exception as e:
                log.error(f"LLM Sampler batch error: {e}")
                continue

            items = obj.get("constraints", [])
            if not isinstance(items, list):
                log.debug(f"Batch response 'constraints' not a list: {items!r}")
                continue

            for item in items:
                text = str(item.get("text", "")).strip() if isinstance(item, dict) else ""
                if not text or text in seen:
                    continue
                try:
                    self.compiler.compile(text)
                except Exception as e:
                    log.debug(f"Could not parse batch constraint '{text}': {e}")
                    continue

                seen.add(text)
                collected.append(text)
                if len(collected) >= n:
                    break

        if len(collected) < n:
            log.warning(
                f"Batch sampling only produced {len(collected)}/{n} valid constraints "
                f"after {self.sample_attempts} attempts."
            )

        return collected[:n]


    # ---------- Helpers ----------
    @staticmethod
    def make_client(provider: str) -> OpenAI:
        if provider == "ollama":
            host = os.getenv("OLLAMA_HOST", "localhost:11434")
            base_url = os.getenv("OLLAMA_BASE_URL", f"http://{host}/v1")
            log.info(f"Using {base_url}")
            return OpenAI(
                base_url=base_url, api_key=os.getenv("OLLAMA_API_KEY", "ollama")
            )
        elif provider == "openai":
            return OpenAI()
        raise ValueError("provider must be 'ollama' or 'openai'")

    @staticmethod
    def build_props_block(
        props: Dict[str, List[str]], ops: List[str], relations: Dict[str, List[str]]
    ) -> Tuple[str, str, str]:
        props_lines = [f"{p} = [{', '.join(vals)}]" for p, vals in props.items()]
        rel_lines = [f"{p} = [{', '.join(vals)}]" for p, vals in relations.items()]

        return "\n".join(props_lines), ", ".join(ops), "\n".join(rel_lines)

    def build_user_prompt(
        self,
        props: Dict[str, List[str]],
        relations: Dict[str, List[str]],
        ops: List[str],
        existing: List[Dict[str, Any]],
        examples: List[str],
    ) -> str:

        props_block, ops_block, rel_block = LLMSampler.build_props_block(
            props, ops, relations
        )
        existing_texts = [
            c["text"] for c in existing if isinstance(c, dict) and "text" in c
        ]
        if existing_texts:
            existing_block = json.dumps(existing_texts, ensure_ascii=False, indent=2)
        else:
            existing_block = "[]"

        # In the following, you are given some examples of observations:
        if examples:
            example_block = ""
            for n, example in enumerate(examples):
                example_block += f"Example {n+1}:\n{example}\n\n"
        else:
            example_block = ""

        if self.generation == 0:
            progress_block = "Start with simple single-object constraints."
        else:
            progress_block = ""

        return self.user_prompt_template.format(
            props_block=props_block,
            ops_block=ops_block,
            existing_block=existing_block,
            examples_block=example_block,
            relations_block=rel_block,
            progress_block=progress_block,
        )

    def build_batch_user_prompt(
        self,
        props: Dict[str, List[str]],
        relations: Dict[str, List[str]],
        ops: List[str],
        n: int,
        examples: List[str],
    ) -> str:
        # Batch sampling is only used for initial-population sampling, where
        # every individual starts from an empty constraint list, so there is
        # no per-individual "existing" state to condition on (unlike
        # build_user_prompt, used by sample_conditional_constraint).
        props_block, ops_block, rel_block = LLMSampler.build_props_block(
            props, ops, relations
        )
        existing_block = "[]"

        if examples:
            example_block = ""
            for i, example in enumerate(examples):
                example_block += f"Example {i+1}:\n{example}\n\n"
        else:
            example_block = ""

        if self.generation == 0:
            progress_block = "Start with simple single-object constraints."
        else:
            progress_block = ""

        return self.batch_user_prompt_template.format(
            props_block=props_block,
            ops_block=ops_block,
            existing_block=existing_block,
            examples_block=example_block,
            relations_block=rel_block,
            progress_block=progress_block,
            n=n,
        )

    @staticmethod
    def call_once(
        client: OpenAI,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        seed: int,
        think: Optional[bool] = None,
        native_chat_url: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if think is not None and native_chat_url is not None:
            # Ollama's OpenAI-compat endpoint does not honor "think"; go through
            # the native /api/chat endpoint instead. See LLMSampler.__init__ note.
            resp = requests.post(
                native_chat_url,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "think": think,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": temperature, "seed": seed},
                },
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            log.debug(f"content: {content}")
            return json.loads(content)

        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            seed=seed,
            response_format={"type": "json_object"},
            extra_body=extra_body,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content
        log.debug(f"content: {content}")
        try:
            return json.loads(content)
        except Exception:
            # Try to salvage JSON
            s, e = content.find("{"), content.rfind("}")
            if s != -1 and e != -1 and e > s:
                return json.loads(content[s : e + 1])
            raise RuntimeError(f"Non-JSON response:\n{content}")
