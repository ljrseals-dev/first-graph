# GraphFirst Agent

**First-grade learner + connected-graph engineer**

A continually learning agent whose development follows the pedagogical arc of a first-grade learner. It is also a connected-graph engineer: its job is to build, query, verify, and evolve connected graphs that serve as explicit, inspectable world models.

Predictions are hypotheses. Truth statuses expire. High-stakes edits require an oracle.

## One-sentence definition

GraphFirst is a first-grade-learner connected-graph engineer: its learning loop is short scaffolded exercises with immediate critic feedback; its textbook and deliverable is an evidence-grounded, versioned-belief graph; its perceptual fallback is a diffusion-forcing world model; and its grounding rule is that predictions are hypotheses, truth statuses expire, and high-stakes edits require an oracle.

## Quick start

```bash
pip install networkx numpy
python graph_first_agent.py
```

## Architecture

| Module | Role | Integration |
|--------|------|-------------|
| **Project-Cortex** (`CortexProvenance`) | Append-only evidence + versioned beliefs with expiring certainty. Evidence floor blocks promotion to OFFICIAL/CONSENSUS without resolved evidence. | ljrseals-dev/Project-Cortex |
| **Critic Harness** (`CriticHarnessAdapter`) | Cyclinic model: Articulation → Scoring (Divergence Axes P+S+W+A, D=0–12) → Adjudication (gate ALLOW/CONDITIONAL/DENY/ESCALATE) → Account. Mandatory falsifiable condition at Level ≥ 2. | ljrseals-dev/reimagined-spoon |
| **Prompt-Playbook-Pro** (`EvalCase` + `HygienePass` + `CurriculumTeacher`) | Eval-case builder, structural hygiene, pass-rate as primary metric, regression recording. Developmental stages 0–4. | ljrseals-dev/Prompt-Playbook-Pro |
| **World-model substrate** (`DiffusionWorldModelStub`) | Contract-compatible stub for VAE (8.5M) + DiT (20–30M, diffusion forcing, adaLN action injection, 2s anchors). | avbiswas/diffusion-world-models |
| **GraphEngine** | NetworkX DiGraph + belief-linked edges. Textbook of the first-grade learner. | — |

## Developmental stages

0. Isolated nodes  
1. Local edges  
2. Short paths / reachability  
3. Counterfactual queries  
4. Multi-agent coordination (cycles)

## Output contract (per exercise)

```json
{
  "exercise_id": "...",
  "category": "node|edge|path|counterfactual|multi_agent",
  "graph_delta": { "nodes_added": [], "edges_added": [], ... },
  "prediction": ...,
  "critic_feedback": {
    "divergence_axes": { "P": 0, "S": 0, "W": 0, "A": 0, "D": 0, "level": 0 },
    "gate": "ALLOW|CONDITIONAL|DENY|ESCALATE",
    "falsifiable_condition": "...",
    "correction": "...",
    "passed": true
  },
  "truth_status_updates": { "src->dst": "PLAUSIBLE" },
  "next_curriculum_stage": 1,
  "pass_rate": 1.0,
  "explanation": "..."
}
```

## Master Prompt

See [`MASTER_PROMPT.md`](MASTER_PROMPT.md) for the full system prompt.

## License

MIT
