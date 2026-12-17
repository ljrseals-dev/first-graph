"""
graph_first_agent.py
====================
A first-grade learner + connected-graph engineer.

Dependencies:
    pip install networkx numpy

ljrseals-dev tool integration points:
    - reimagined-spoon   : Critic Harness (cyclinic model, Divergence Score D=P+S+W+A)
    - Prompt-Playbook-Pro: eval-case builder, hygiene pass, pass-rate tracking
    - Project-Cortex     : evidence-based versioned beliefs, truth-status provenance

World-model substrate:
    https://github.com/avbiswas/diffusion-world-models
    (VAE 8.5M params, 256x144 <-> 8x18x32 latents;
     DiT 20-30M params, SkyReelsV2Transformer3DModel tiny,
     flow matching + diffusion forcing, 4-frame blocks at 5 fps,
     adaLN action injection, 2s anchor frames)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum

import networkx as nx
import numpy as np

# ===========================================================================
# MODULE 1 — Project-Cortex provenance model (ljrseals-dev/Project-Cortex)
# ===========================================================================

TRUTH_STATUSES = ("OFFICIAL", "CONSENSUS", "PLAUSIBLE", "SPECULATIVE", "UNKNOWN")


class TruthStatus(str, Enum):
    OFFICIAL = "OFFICIAL"
    CONSENSUS = "CONSENSUS"
    PLAUSIBLE = "PLAUSIBLE"
    SPECULATIVE = "SPECULATIVE"
    UNKNOWN = "UNKNOWN"


@dataclass
class EvidenceRecord:
    evidence_id: str
    kind: str
    payload: Any
    resolved: bool = False
    source_ref: Optional[str] = None


@dataclass
class Belief:
    claim_id: str
    statement: str
    status: TruthStatus = TruthStatus.UNKNOWN
    confidence: float = 0.0
    version: int = 1
    evidence_ids: List[str] = field(default_factory=list)
    expires_at_step: Optional[int] = None
    superseded_by: Optional[str] = None


class CortexProvenance:
    def __init__(self):
        self.evidence: Dict[str, EvidenceRecord] = {}
        self.beliefs: Dict[str, Belief] = {}
        self.history: Dict[str, List[Dict[str, Any]]] = {}

    def add_evidence(self, kind: str, payload: Any,
                     resolved: bool = False,
                     source_ref: Optional[str] = None) -> EvidenceRecord:
        eid = f"ev-{uuid.uuid4().hex[:10]}"
        rec = EvidenceRecord(eid, kind, payload, resolved, source_ref)
        self.evidence[eid] = rec
        return rec

    def register_belief(self, statement: str,
                        status: TruthStatus = TruthStatus.UNKNOWN,
                        confidence: float = 0.0,
                        evidence_ids: Optional[List[str]] = None) -> Belief:
        cid = f"belief-{uuid.uuid4().hex[:10]}"
        b = Belief(cid, statement, status, confidence,
                   evidence_ids=evidence_ids or [])
        self.beliefs[cid] = b
        self._log(cid, "registered", status.value, confidence, b.evidence_ids)
        return b

    def promote_belief(self, claim_id: str, new_status: TruthStatus,
                       confidence: float, evidence_ids: List[str]) -> Belief:
        b = self.beliefs[claim_id]
        resolved = [e for e in evidence_ids
                    if e in self.evidence and self.evidence[e].resolved]
        if new_status in (TruthStatus.OFFICIAL, TruthStatus.CONSENSUS) and not resolved:
            raise ValueError(
                f"Cannot promote {claim_id} to {new_status.value}: "
                "no resolved evidence. Evidence floor is binding."
            )
        b.status = new_status
        b.confidence = confidence
        b.version += 1
        b.evidence_ids = list(dict.fromkeys(b.evidence_ids + evidence_ids))
        self._log(claim_id, "promoted", new_status.value, confidence, b.evidence_ids)
        return b

    def expire(self, claim_id: str, at_step: int):
        self.beliefs[claim_id].expires_at_step = at_step

    def _log(self, claim_id: str, action: str, status: str,
             confidence: float, evidence_ids: List[str]):
        self.history.setdefault(claim_id, []).append({
            "action": action, "status": status,
            "confidence": confidence, "evidence_ids": list(evidence_ids),
        })


# ===========================================================================
# MODULE 2 — Critic Harness adapter (ljrseals-dev/reimagined-spoon)
# ===========================================================================

class GateVerdict(str, Enum):
    ALLOW = "ALLOW"
    CONDITIONAL = "CONDITIONAL"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


@dataclass
class DivergenceAxes:
    P: int = 0
    S: int = 0
    W: int = 0
    A: int = 0

    @property
    def D(self) -> int:
        return self.P + self.S + self.W + self.A

    @property
    def level(self) -> int:
        if self.D == 0:   return 0
        if self.D <= 2:   return 1
        if self.D <= 4:   return 2
        if self.D <= 6:   return 3
        if self.D <= 8:   return 4
        if self.D <= 10:  return 5
        return 6


@dataclass
class CriticResult:
    axes: DivergenceAxes
    gate: GateVerdict
    correction: str
    falsifiable_condition: str
    evidence_ids: List[str] = field(default_factory=list)
    passed: bool = False


class CriticHarnessAdapter:
    def __init__(self, provenance: CortexProvenance):
        self.provenance = provenance

    def adjudicate(self, exercise: Dict[str, Any],
                   graph_delta: Dict[str, Any],
                   prediction: Any) -> CriticResult:
        criterion = exercise["success_criterion"]
        axes = DivergenceAxes()
        correction = ""
        falsifiable = ""
        passed = False

        if criterion == "node_exists":
            passed = bool(graph_delta.get("nodes_added"))
            if not passed:
                axes.W = 2
                correction = "Add the missing node; the graph does not yet contain the required node."
                falsifiable = "The node is present in the graph store."
        elif criterion == "edge_exists":
            passed = bool(graph_delta.get("edges_added"))
            if not passed:
                axes.W = 2
                correction = ("Add the missing edge; the graph does not yet "
                              "contain the required relation.")
                falsifiable = "The edge is present in the graph store."
        elif criterion == "reachability":
            passed = bool(prediction)
            if not passed:
                axes.P = 1
                axes.W = 1
                correction = ("The predicted path does not exist. Check "
                              "intermediate nodes and edge direction.")
                falsifiable = "nx.has_path(graph, src, dst) returns True."
        elif criterion == "counterfactual_consistency":
            passed = prediction in (True, False)
            if not passed:
                axes.A = 2
                correction = ("Return a concrete true/false answer for the "
                              "counterfactual, not an unresolved token.")
                falsifiable = "Prediction is exactly True or False."
        elif criterion == "cycle_exists":
            passed = bool(graph_delta.get("cycle_created"))
            if not passed:
                axes.S = 2
                correction = "Close the cycle; the multi-agent subgraph is not strongly connected."
                falsifiable = "nx.is_strongly_connected(component) is True."
        else:
            passed = True

        if axes.level == 0 and passed:
            gate = GateVerdict.ALLOW
        elif axes.level <= 2 and passed:
            gate = GateVerdict.CONDITIONAL
        elif axes.level >= 4:
            gate = GateVerdict.DENY
        else:
            gate = GateVerdict.ESCALATE

        if axes.level >= 2 and not falsifiable:
            falsifiable = "Re-run the eval case and check the success criterion."

        # Account: record in provenance (PLAUSIBLE does not require resolved evidence)
        claim = self.provenance.register_belief(
            statement=f"exercise {exercise['case_id']} pass={passed}",
            status=TruthStatus.PLAUSIBLE if passed else TruthStatus.SPECULATIVE,
            confidence=1.0 - (axes.D / 12.0),
        )
        # Only promote when we have evidence or status is not high-stakes
        try:
            self.provenance.promote_belief(
                claim.claim_id,
                TruthStatus.PLAUSIBLE if passed else TruthStatus.SPECULATIVE,
                confidence=1.0 - (axes.D / 12.0),
                evidence_ids=[],
            )
        except ValueError:
            pass  # evidence floor blocked a high promotion; keep registered status

        return CriticResult(
            axes=axes,
            gate=gate,
            correction=correction,
            falsifiable_condition=falsifiable,
            passed=passed,
        )


# ===========================================================================
# MODULE 3 — Prompt-Playbook-Pro eval-case builder
# ===========================================================================

@dataclass
class EvalCase:
    case_id: str
    category: str
    input: Dict[str, Any]
    success_criterion: str
    passed: Optional[bool] = None
    version: str = "v0"


class HygienePass:
    def check(self, case: EvalCase) -> List[str]:
        issues: List[str] = []
        if not case.case_id:
            issues.append("role: case_id missing")
        if not case.category:
            issues.append("concerns: category missing")
        if not case.input:
            issues.append("data: input empty")
        if not case.success_criterion:
            issues.append("contract: success_criterion missing")
        return issues


class CurriculumTeacher:
    def __init__(self):
        self.stage = 0
        self.case_counter = 0
        self.hygiene = HygienePass()
        self.pass_history: List[float] = []
        self.regressions: List[str] = []

    def _next_id(self, prefix: str) -> str:
        self.case_counter += 1
        return f"{prefix}-{self.case_counter:04d}"

    def next_exercise(self, graph: nx.DiGraph) -> EvalCase:
        if self.stage == 0:
            case = EvalCase(
                case_id=self._next_id("node"),
                category="node",
                input={"action": "add_node",
                       "node_id": f"node_{self.case_counter}"},
                success_criterion="node_exists",
            )
        elif self.stage == 1:
            nodes = list(graph.nodes)
            if len(nodes) < 2:
                self.stage = 0
                return self.next_exercise(graph)
            case = EvalCase(
                case_id=self._next_id("edge"),
                category="edge",
                input={"action": "add_edge",
                       "src": nodes[-2], "dst": nodes[-1]},
                success_criterion="edge_exists",
            )
        elif self.stage == 2:
            nodes = list(graph.nodes)
            if len(nodes) < 2:
                self.stage = 1
                return self.next_exercise(graph)
            case = EvalCase(
                case_id=self._next_id("path"),
                category="path",
                input={"action": "reachability",
                       "src": nodes[0], "dst": nodes[-1]},
                success_criterion="reachability",
            )
        elif self.stage == 3:
            nodes = list(graph.nodes)
            if not nodes:
                self.stage = 0
                return self.next_exercise(graph)
            case = EvalCase(
                case_id=self._next_id("counterfactual"),
                category="counterfactual",
                input={"action": "counterfactual", "node": nodes[0],
                       "edge": (nodes[-1], nodes[0]) if len(nodes) > 1 else None},
                success_criterion="counterfactual_consistency",
            )
        else:
            nodes = list(graph.nodes)
            if len(nodes) < 3:
                self.stage = 2
                return self.next_exercise(graph)
            a, b, c = nodes[0], nodes[1], nodes[2]
            case = EvalCase(
                case_id=self._next_id("multi"),
                category="multi_agent",
                input={"action": "add_edge_cycle",
                       "edges": [(a, b), (b, c), (c, a)]},
                success_criterion="cycle_exists",
            )

        issues = self.hygiene.check(case)
        if issues:
            raise ValueError(f"Hygiene pass failed: {issues}")
        return case

    def record(self, case: EvalCase):
        self.pass_history.append(1.0 if case.passed else 0.0)
        if self.pass_history and self.pass_history[-1] == 0.0:
            self.regressions.append(case.case_id)

    @property
    def pass_rate(self) -> float:
        if not self.pass_history:
            return 0.0
        return sum(self.pass_history) / len(self.pass_history)

    def advance(self):
        self.stage = min(self.stage + 1, 4)


# ===========================================================================
# MODULE 4 — World-model substrate (avbiswas/diffusion-world-models)
# ===========================================================================

class DiffusionWorldModelStub:
    def __init__(self, latent_dim: int = 8, seed: int = 0):
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(seed)
        self._encoder = self.rng.normal(size=(64, latent_dim))
        self._decoder = self.rng.normal(size=(latent_dim, 16))

    def encode(self, obs: Dict[str, Any]) -> np.ndarray:
        vec = np.zeros(64, dtype=float)
        for i, v in enumerate(obs.get("numeric_features", [])):
            if i < 64:
                vec[i] = float(v)
        return np.tanh(vec @ self._encoder)

    def decode(self, latent: np.ndarray) -> Dict[str, Any]:
        out = np.tanh(latent @ self._decoder)
        return {"numeric_features": out.tolist(), "label": "decoded_observation"}

    def predict_next(self, latent: np.ndarray, action: str) -> np.ndarray:
        delta = {"hard-left": -0.3, "hard-right": 0.3,
                 "straight": 0.0, "throttle": 0.1, "brake": -0.1}.get(action, 0.0)
        return np.tanh(latent + delta * self.rng.normal(size=self.latent_dim) * 0.1)

    def anchor(self, latent: np.ndarray, real_latent: np.ndarray,
               blend: float = 0.5) -> np.ndarray:
        return (1.0 - blend) * latent + blend * real_latent


# ===========================================================================
# MODULE 5 — Graph engine (the learner's textbook)
# ===========================================================================

class GraphEngine:
    def __init__(self, provenance: CortexProvenance):
        self.graph = nx.DiGraph()
        self.provenance = provenance
        self.edge_beliefs: Dict[Tuple[str, str], str] = {}

    def add_node(self, node_id: str, **attrs):
        self.graph.add_node(node_id, **attrs)

    def add_edge(self, src: str, dst: str,
                 status: TruthStatus = TruthStatus.UNKNOWN, **attrs):
        self.graph.add_edge(src, dst, **attrs)
        claim = self.provenance.register_belief(
            statement=f"edge {src}->{dst} exists",
            status=status,
            confidence=0.5,
        )
        self.edge_beliefs[(src, dst)] = claim.claim_id

    def remove_edge(self, src: str, dst: str):
        if self.graph.has_edge(src, dst):
            self.graph.remove_edge(src, dst)
            self.edge_beliefs.pop((src, dst), None)

    def reachable(self, src: str, dst: str) -> bool:
        return nx.has_path(self.graph, src, dst)

    def strong_component(self, nodes: List[str]) -> bool:
        sub = self.graph.subgraph(nodes)
        return nx.is_strongly_connected(sub)

    def apply_delta(self, delta: Dict[str, Any]) -> Dict[str, Any]:
        result = {"nodes_added": [], "edges_added": [], "edges_removed": [],
                  "cycle_created": False}
        if "node" in delta:
            self.add_node(delta["node"])
            result["nodes_added"].append(delta["node"])
        if "edge" in delta:
            src, dst = delta["edge"]
            self.add_edge(src, dst, status=TruthStatus.PLAUSIBLE)
            result["edges_added"].append((src, dst))
        if "remove_edge" in delta:
            src, dst = delta["remove_edge"]
            self.remove_edge(src, dst)
            result["edges_removed"].append((src, dst))
        if "edges" in delta:
            nodes = [n for pair in delta["edges"] for n in pair]
            for src, dst in delta["edges"]:
                self.add_edge(src, dst, status=TruthStatus.PLAUSIBLE)
                result["edges_added"].append((src, dst))
            if self.strong_component(list(dict.fromkeys(nodes))):
                result["cycle_created"] = True
        return result


# ===========================================================================
# MODULE 6 — Student agent
# ===========================================================================

class GraphFirstStudent:
    def __init__(self, seed: int = 42):
        self.world_model = DiffusionWorldModelStub(seed=seed)
        self.provenance = CortexProvenance()
        self.critic = CriticHarnessAdapter(self.provenance)
        self.graph = GraphEngine(self.provenance)
        self.teacher = CurriculumTeacher()
        self.episode_log: List[Dict[str, Any]] = []
        self.step = 0

    def ingest(self, observation: Dict[str, Any]) -> np.ndarray:
        return self.world_model.encode(observation)

    def represent(self, latent: np.ndarray, exercise: EvalCase) -> Dict[str, Any]:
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
            return self.graph.reachable(exercise.input["src"],
                                        exercise.input["dst"])
        if action == "counterfactual":
            edge = exercise.input.get("edge")
            if edge is None:
                return False
            src, dst = edge
            if not self.graph.graph.has_edge(src, dst):
                return False
            self.graph.remove_edge(src, dst)
            still = self.graph.reachable(src, dst)
            self.graph.add_edge(src, dst, status=TruthStatus.PLAUSIBLE)
            return not still
        if action == "add_edge_cycle":
            return True
        return True

    def run_episode(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        self.step += 1
        latent = self.ingest(observation)
        exercise = self.teacher.next_exercise(self.graph.graph)

        delta = self.represent(latent, exercise)
        graph_delta = self.graph.apply_delta(delta)
        prediction = self.predict(exercise)

        critic_result = self.critic.adjudicate(
            exercise=asdict(exercise),
            graph_delta=graph_delta,
            prediction=prediction,
        )
        exercise.passed = critic_result.passed

        self.teacher.record(exercise)
        if critic_result.passed:
            self.teacher.advance()

        for (src, dst), claim_id in list(self.graph.edge_beliefs.items()):
            if self.step % 10 == 0:
                self.provenance.expire(claim_id, at_step=self.step + 20)

        output = {
            "exercise_id": exercise.case_id,
            "category": exercise.category,
            "graph_delta": graph_delta,
            "prediction": prediction,
            "critic_feedback": {
                "divergence_axes": {
                    "P": critic_result.axes.P,
                    "S": critic_result.axes.S,
                    "W": critic_result.axes.W,
                    "A": critic_result.axes.A,
                    "D": critic_result.axes.D,
                    "level": critic_result.axes.level,
                },
                "gate": critic_result.gate.value,
                "falsifiable_condition": critic_result.falsifiable_condition,
                "correction": critic_result.correction,
                "passed": critic_result.passed,
            },
            "truth_status_updates": {
                f"{src}->{dst}": self.provenance.beliefs[cid].status.value
                for (src, dst), cid in self.graph.edge_beliefs.items()
            },
            "next_curriculum_stage": self.teacher.stage,
            "pass_rate": self.teacher.pass_rate,
            "explanation": self._explain(exercise, critic_result),
        }
        self.episode_log.append(output)
        return output

    def _explain(self, exercise: EvalCase, critic: CriticResult) -> str:
        if critic.passed:
            return (f"Exercise {exercise.case_id} passed with gate "
                    f"{critic.gate.value} (D={critic.axes.D}). "
                    f"Stage advanced to {self.teacher.stage}. "
                    f"Graph: {self.graph.graph.number_of_nodes()} nodes, "
                    f"{self.graph.graph.number_of_edges()} edges. "
                    f"Pass rate: {self.teacher.pass_rate:.2f}.")
        return (f"Exercise {exercise.case_id} failed with gate "
                f"{critic.gate.value} (D={critic.axes.D}). "
                f"Correction: {critic.correction} "
                f"Falsifiable condition: {critic.falsifiable_condition}")


# ===========================================================================
# MODULE 7 — Demo
# ===========================================================================

def demo():
    agent = GraphFirstStudent(seed=7)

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
    print("Pass rate:", agent.teacher.pass_rate)
    print("Regressions:", agent.teacher.regressions)

    print("\nProject-Cortex provenance history (first belief):")
    first = next(iter(agent.provenance.history))
    print(json.dumps(agent.provenance.history[first], indent=2))


if __name__ == "__main__":
    demo()
