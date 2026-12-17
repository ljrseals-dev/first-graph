# GraphFirst Agent

**First-grade learner + connected-graph engineer**

A continually learning agent whose development follows the pedagogical arc of a first-grade learner. It is also a connected-graph engineer: its job is to build, query, verify, and evolve connected graphs that serve as explicit, inspectable world models.

## Concept

- **Classroom**: stream of multimodal observations
- **Textbook**: evolving, inspectable graph (NetworkX)
- **Homework**: graph construction and verification under a pedagogical controller
- **World-model substrate**: optional VAE + DiT + diffusion-forcing (from [avbiswas/diffusion-world-models](https://github.com/avbiswas/diffusion-world-models)); currently a lightweight CPU stub
- **Feedback**: Critic Harness (inspired by ljrseals-dev/reimagined-spoon)
- **Curriculum**: Eval-case discipline (inspired by ljrseals-dev/Prompt-Playbook-Pro)
- **Provenance**: Truth-status vocabulary OFFICIAL / CONSENSUS / PLAUSIBLE / SPECULATIVE / UNKNOWN (inspired by ljrseals-dev/Project-Cortex)

## Quick start

```bash
pip install networkx numpy
python graph_first_agent.py
```

## Master Prompt

See `MASTER_PROMPT.md` for the full system prompt that defines the agent's developmental loop, responsibilities, tooling contract, and output schema.

## Files

- `graph_first_agent.py` — single-file, CPU-runnable scaffold
- `MASTER_PROMPT.md` — system prompt for the agent
- `README.md` — this file

## Integration points

| Component | Role | Swap target |
|-----------|------|-------------|
| WorldModelStub | encode / decode / predict_next | avbiswas/diffusion-world-models VAE+DiT |
| CriticHarnessAdapter | score micro-exercises + concrete corrections | ljrseals-dev/reimagined-spoon |
| CurriculumTeacher + EvalCase | developmental schedule + eval cases | ljrseals-dev/Prompt-Playbook-Pro |
| EdgeProvenance | truth-status labels | ljrseals-dev/Project-Cortex |

## License

MIT
