"""
graph_first_agent.py
====================
A first-grade learner + connected-graph engineer.

Dependencies:
    pip install networkx numpy

Optional world-model substrate:
    https://github.com/avbiswas/diffusion-world-models
    (swap WorldModelStub for the real VAE/DiT wrapper)

ljrseals-dev tools referenced:
    https://github.com/ljrseals-dev/reimagined-spoon   (Critic Harness)
    https://github.com/ljrseals-dev/Prompt-Playbook-Pro (Eval cases / prompt hygiene)
    https://github.com/ljrseals-dev/Project-Cortex      (Truth-status provenance)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# 1. Provenance vocabulary (Project-Cortex truth-status discipline)
# ---------------------------------------------------------------------------

TRUTH_STATUSES = ("OFFICIAL", "CONSENSUS", "PLAUSIBLE", "SPECULATIVE", "UNKNOWN")


@dataclass
class EdgeProvenance:
    status: str = "UNKNOWN"
    source: str = "observation"
    verified_by: Optional[str] = None


# ---------------------------------------------------------------------------
# 2. World-model substrate (stub; replace with avbiswas/diffusion-world-models)
# ---------------------------------------------------------------------------

class WorldModelStub:
    """
    Lightweight stand-in for the VAE + DiT + diffusion-forcing substrate
    described in the GTA-6 world-model talk.

    encode(obs) -> latent vector
    decode(latent) -> symbolic observation dict
    predict_next(latent, action) -> predicted next latent
    """

    def __init__(self, latent_dim: int = 8, seed: int = 0):
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(seed)
        self._encoder = self.rng.normal(size=(64, latent_dim))
        self._decoder = self.rng.normal(size=(latent_dim, 16))

    def encode(self, obs: Dict[str, Any]) -> np.ndarray:
        # Flatten a small numeric observation into a latent.
        vec = np.zeros(64, dtype=float)
        for i, v in enumerate(obs.get("numeric_features", [])):
            if i < 64:
                vec[i] = float(v)
        return np.tanh(vec @ self._encoder)

    def decode(self, latent: np.ndarray) -> Dict[str, Any]:
        out = np.tanh(latent @ self._decoder)
        return {
            "numeric_features": out.tolist(),
            "label": "decoded_observation",
        }

    def predict_next(self, latent: np.ndarray, action: str) -> np.ndarray:
        # Action-conditioned transition: hard-left / hard-right / straight.
        delta = {"hard-left": -0.3, "hard-right": 0.3, "straight": 0.0}.get(action, 0.0)
        return np.tanh(latent + delta * self.rng.normal(size=self.latent_dim) * 0.1)


# ---------------------------------------------------------------------------
# 3. Critic Harness adapter (ljrseals-dev/reimagined-spoon)
# ---------------------------------------------------------------------------

@dataclass
class CriticResult:
    score: float
    correction: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)


class CriticHarnessAdapter:
    """
    Adapter for the Critic Harness described in:
        https://github.com/ljrseals-dev/reimagined-spoon

    The real harness evaluates a graph edit against a stated success criterion
    and returns a CriticResult. This local adapter implements the same contract
    so the loop runs without external services. Replace `score_edit` with a
    subprocess call to the harness's CLI or Python entry point when available.
    """

    def score_edit(
        self,
        exercise: Dict[str, Any],
        graph_delta: Dict[str, Any],
        prediction: Any,
    ) -> CriticResult:
        criterion = exercise["success_criterion"]
        if criterion == "node_exists":
            passed = bool(graph_delta.get("nodes_added"))
            correction = "" if passed else "Add the missing node; the graph does not yet contain the required node."
        elif criterion == "edge_exists":
            passed = bool(graph_delta.get("edges_added"))
            correction = "" if passed else "Add the missing edge; the graph does not yet contain the required relation."
        elif criterion == "reachability":
            passed = bool(prediction)
            correction = "" if passed else "The predicted path does not exist. Check intermediate nodes and edge direction."
        elif criterion == "counterfactual_consistency":
            passed = prediction in (True, False)
            correction = "" if passed else "Return a concrete true/false answer for the counterfactual, not an unresolved token."
        elif criterion == "cycle_exists":
            passed = bool(graph_delta.get("edges_added"))
            correction = "" if passed else "Add the cycle edges; the graph does not yet contain the required cycle."
        else:
            passed = True
            correction = ""

        score = 1.0 if passed else 0.0
        return CriticResult(
            score=score,
            correction=correction,
            passed=passed,
            details={"criterion": criterion},
        )


# ---------------------------------------------------------------------------
# 4. Curriculum teacher (Prompt-Playbook-Pro eval-case discipline)
# ---------------------------------------------------------------------------

@dataclass
class EvalCase:
    case_id: str
    category: str          # node, edge, path, counterfactual, multi_agent
    input: Dict[str, Any]
    success_criterion: str
    passed: Optional[bool] = None


class CurriculumTeacher:
    """
    Developmental schedule:
        stage 0: isolated nodes
        stage 1: local edges
        stage 2: short paths / reachability
        stage 3: counterfactual queries
        stage 4: multi-agent coordination graphs

    Each stage emits EvalCase objects in the style of Prompt-Playbook-Pro.
    """

    def __init__(self):
        self.stage = 0
        self.case_counter = 0

    def _next_id(self, prefix: str) -> str:
        self.case_counter += 1
        return f"{prefix}-{self.case_counter:04d}"

    def next_exercise(self, graph: nx.DiGraph) -> EvalCase:
        if self.stage == 0:
            node_id = f"node_{self.case_counter}"
            return EvalCase(
                case_id=self._next_id("node"),
                category="node",
                input={"action": "add_node", "node_id": node_id},
                success_criterion="node_exists",
            )
        if self.stage == 1:
            # Pick two existing nodes and ask for a local edge.
            nodes = list(graph.nodes)
            if len(nodes) < 2:
                self.stage = 0
                return self.next_exercise(graph)
            src, dst = nodes[-2], nodes[-1]
            return EvalCase(
                case_id=self._next_id("edge"),
                category="edge",
                input={"action": "add_edge", "src": src, "dst": dst},
                success_criterion="edge_exists",
            )
        if self.stage == 2:
            nodes = list(graph.nodes)
            if len(nodes) < 2:
                self.stage = 1
                return self.next_exercise(graph)
            src, dst = nodes[0], nodes[-1]
            return EvalCase(
                case_id=self._next_id("path"),
                category="path",
                input={"action": "reachability", "src": src, "dst": dst},
                success_criterion="reachability",
            )
        if self.stage == 3:
            nodes = list(graph.nodes)
            if not nodes:
                self.stage = 0
                return self.next_exercise(graph)
            node = nodes[0]
            return EvalCase(
                case_id=self._next_id("counterfactual"),
                category="counterfactual",
                input={"action": "counterfactual", "node": node, "edge": (nodes[-1], node) if len(nodes) > 1 else None},
                success_criterion="counterfactual_consistency",
            )
        # stage 4: multi-agent coordination — add two edges that form a cycle.
        nodes = list(graph.nodes)
        if len(nodes) < 3:
            self.stage = 2
            return self.next_exercise(graph)
        a, b, c = nodes[0], nodes[1], nodes[2]
        return EvalCase(
            case_id=self._next_id("multi"),
            category="multi_agent",
            input={"action": "add_edge_cycle", "edges": [(a, b), (b, c), (c, a)]},
            success_criterion="cycle_exists",
        )

    def advance(self):
        self.stage = min(self.stage + 1, 4)


# ---------------------------------------------------------------------------
# 5. Graph engine (the learner's textbook)
# ---------------------------------------------------------------------------

class GraphEngine:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.provenance: Dict[Tuple[str, str], EdgeProvenance] = {}

    def add_node(self, node_id: str, **attrs):
        self.graph.add_node(node_id, **attrs)

    def add_edge(self, src: str, dst: str, status: str = "UNKNOWN", **attrs):
        self.graph.add_edge(src, dst, **attrs)
        self.provenance[(src, dst)] = EdgeProvenance(status=status, source="graph_engine")

    def remove_edge(self, src: str, dst: str):
        if self.graph.has_edge(src, dst):
            self.graph.remove_edge(src, dst)
            self.provenance.pop((src, dst), None)

    def reachable(self, src: str, dst: str) -> bool:
        return nx.has_path(self.graph, src, dst)

    def has_cycle(self) -> bool:
        return not nx.is_directed_acyclic_graph(self.graph)

    def apply_delta(self, delta: Dict[str, Any]) -> Dict[str, Any]:
        result = {"nodes_added": [], "edges_added": [], "edges_removed": []}
        if "node" in delta:
            self.add_node(delta["node"])
            result["nodes_added"].append(delta["node"])
        if "edge" in delta:
            src, dst = delta["edge"]
            self.add_edge(src, dst)
            result["edges_added"].append((src, dst))
        if "remove_edge" in delta:
            src, dst = delta["remove_edge"]
            self.remove_edge(src, dst)
            result["edges_removed"].append((src, dst))
        if "edges" in delta:
            for src, dst in delta["edges"]:
                self.add_edge(src, dst)
                result["edges_added"].append((src, dst))
        return result


# ---------------------------------------------------------------------------
# 6. Student agent: orchestrates the loop
# ---------------------------------------------------------------------------

class GraphFirstStudent:
    def __init__(self, seed: int = 42):
        self.world_model = WorldModelStub(seed=seed)
        self.graph = GraphEngine()
        self.teacher = CurriculumTeacher()
        self.critic = CriticHarnessAdapter()
        self.episode_log: List[Dict[str, Any]] = []

    def ingest(self, observation: Dict[str, Any]) -> np.ndarray:
        """Encode a raw observation into a latent vector."""
        return self.world_model.encode(observation)

    def represent(self, latent: np.ndarray, exercise: EvalCase) -> Dict[str, Any]:
        """
        Convert a latent + exercise into a graph delta.
        This is where a real world-model decoder would produce symbolic
        candidates; here we map the exercise action directly.
        """
        action = exercise.input["action"]
        if action == "add_node":
            return {"node": exercise.input["node_id"]}
        if action == "add_edge":
            return {"edge": (exercise.input["src"], exercise.input["dst"])}
        if action == "add_edge_cycle":
            return {"edges": exercise.input["edges"]}
        if action in ("reachability", "counterfactual"):
            return {}
        raise ValueError(f"Unsupported action: {action}")

    def predict(self, exercise: EvalCase) -> Any:
        action = exercise.input["action"]
        if action == "reachability":
            return self.graph.reachable(exercise.input["src"], exercise.input["dst"])
        if action == "counterfactual":
            edge = exercise.input.get("edge")
            if edge is None:
                return False
            # Counterfactual: would removing this edge break reachability?
            src, dst = edge
            if not self.graph.graph.has_edge(src, dst):
                return False
            self.graph.remove_edge(src, dst)
            still_reachable = self.graph.reachable(src, dst)
            self.graph.add_edge(src, dst)  # restore
            return not still_reachable
        if action == "add_edge_cycle":
            # Predict that a cycle will exist after adding the edges.
            return True
        # For add_node / add_edge, prediction is whether the edit will succeed.
        return True

    def run_episode(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        latent = self.ingest(observation)
        exercise = self.teacher.next_exercise(self.graph.graph)

        delta = self.represent(latent, exercise)
        graph_delta = self.graph.apply_delta(delta)
        prediction = self.predict(exercise)

        critic_result = self.critic.score_edit(
            exercise=asdict(exercise),
            graph_delta=graph_delta,
            prediction=prediction,
        )

        # Update pass/fail on the eval case.
        exercise.passed = critic_result.passed

        # Teacher advances if the critic passed; otherwise stay on the same stage.
        if critic_result.passed:
            self.teacher.advance()

        # Build the output contract.
        output = {
            "exercise_id": exercise.case_id,
            "category": exercise.category,
            "graph_delta": graph_delta,
            "prediction": prediction,
            "critic_feedback": {
                "score": critic_result.score,
                "correction": critic_result.correction,
                "passed": critic_result.passed,
            },
            "truth_status_updates": {
                f"{src}->{dst}": self.graph.provenance[(src, dst)].status
                for src, dst in graph_delta.get("edges_added", [])
            },
            "next_curriculum_stage": self.teacher.stage,
            "explanation": self._explain(exercise, critic_result),
        }
        self.episode_log.append(output)
        return output

    def _explain(self, exercise: EvalCase, critic_result: CriticResult) -> str:
        if critic_result.passed:
            return (
                f"Exercise {exercise.case_id} passed. "
                f"Stage advanced to {self.teacher.stage}. "
                f"The graph now contains {self.graph.graph.number_of_nodes()} nodes "
                f"and {self.graph.graph.number_of_edges()} edges."
            )
        return (
            f"Exercise {exercise.case_id} failed with score {critic_result.score:.2f}. "
            f"Correction: {critic_result.correction}"
        )


# ---------------------------------------------------------------------------
# 7. Demo: run a short curriculum
# ---------------------------------------------------------------------------

def demo():
    agent = GraphFirstStudent(seed=7)

    # Simulated observation stream (numeric features + label).
    observations = [
        {"numeric_features": [0.1, 0.2, 0.3], "label": "frame_0"},
        {"numeric_features": [0.4, 0.5, 0.6], "label": "frame_1"},
        {"numeric_features": [0.7, 0.8, 0.9], "label": "frame_2"},
    ]

    for obs in observations:
        result = agent.run_episode(obs)
        print(json.dumps(result, indent=2))

    print("\nFinal graph:")
    print("Nodes:", list(agent.graph.graph.nodes))
    print("Edges:", list(agent.graph.graph.edges))
    print("Provenance:", agent.graph.provenance)


if __name__ == "__main__":
    demo()
