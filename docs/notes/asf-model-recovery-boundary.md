# Model recovery, runtime rehosting, and ASF

## Primary distinction

Christopher Bowen's allocation work principally addresses the **pre-ASF model-recovery
stage**:

```text
Model on disk
  -> inference-engine loading and backend layout transforms
  -> CUDA/UVM allocations in GPU memory
  -> recovered model weights, topology, and supporting buffers
```

His question is what the loaded model looks like in memory, how its allocations can be
identified, and whether the model can be reconstructed or rehosted. Humming, Marlin,
CUTLASS, and similar backend layouts matter at this stage. They determine how disk
weights become executable in-memory weight representations.

ASF starts **after this substrate has been identified**:

```text
Mapped model and runtime allocations
  -> per-layer and per-token activation observations
  -> steering configuration and artifact attribution
  -> inference-time behavior and execution evidence
```

ASF asks which activation transformations were applied during inference, not merely
where the loaded model is stored.

## The allocation table

The Ollama example classifies physical GPU allocations as weights, KV cache, compute
buffers, working buffers, workspaces, and smaller layer tensors. PTE/allocation offsets,
allocation sizes, and recognizable contents provide the mapping.

This answers:

- Which GPU allocations belong to the inference process?
- Where do model weights and major runtime buffers live?
- Can a model's parameters and topology be recovered?
- Can those artifacts be used to instantiate a model elsewhere?

It does not by itself establish which steering transformation affected a specific layer,
token, or request during execution.

## AiP and model rehosting

AI Psychiatry (AiP) recovers Python model objects, lower-level tensor metadata, GPU
weights, and model topology from CPU and GPU memory images. It then instantiates the
recovered model in a controlled laboratory process for white-box testing.

AiP and possible runtime rehosting concern **model recovery and reconstruction**. They
do not establish what computation occurred in the original inference session. A replay
is a new execution, not proof of the earlier one.

Reference:
<https://www.usenix.org/system/files/usenixsecurity24-oygenblik.pdf>

## Complementary forensic layers

| Stage | Evidence | Primary question |
|---|---|---|
| Model-on-disk integrity | Checkpoint payload | Which persistent model artifact was supplied? |
| Model-on-memory recovery | Allocations, tensor metadata, backend layouts, weights | What model was loaded, and where is it in VRAM? |
| Runtime rehosting | Recovered topology, weights, CPU and GPU state | Can a usable model or runtime approximation be reconstructed? |
| Activation-Space Programming | Residual-stream directions, per-layer interventions | How is inference behavior intentionally steered? |
| Activation-Space Forensics | Activation buffers, hooks, runtime configuration, temporal captures | Which computation actually occurred? |

Allocation recovery is therefore useful ASF groundwork, not a competing definition of
ASF. It can resolve device pointers and candidate activation/KV-cache allocations.
Semantic activation attribution remains a separate problem, especially because
transient residual buffers are reused and overwritten.

## Attribution discipline

- Recovering weights from VRAM does not prove a model was executing a particular
  behavior.
- Finding a GLP/steering buffer proves artifact presence, not application.
- Reconstructing a model does not reconstruct the original inference history.
- Humming and Marlin describe executable weight layouts, not NVIDIA LLM allocator
  semantics or residual-stream placement.
- A running-process resurrection requires more than model recovery: CUDA graphs, KV
  paging, allocator state, request queues, and asynchronous execution also matter.
- A credible ASF claim requires activation or trusted telemetry evidence, usually with
  temporal controls, beyond disk-to-VRAM model mapping.
