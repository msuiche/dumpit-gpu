# Muse-Glimmer uncensored delta structure

## Alteration model

The 76 edited matrices contain deliberate, additive low-rank updates. The
updates target matrices that write into the residual stream: attention output
projections and MLP down projections. Their structure is not consistent with a
dense fine-tuning delta or with the standard single-direction formula
`W' = (I - alpha * r * r^T) * W`.

The analysis reconstructed stock BF16 matrices and uncensored Q8_0 runtime
matrices, subtracted them, and used randomized SVD with two power iterations.
Untouched layer-0 matrices were processed as quantization-noise controls.

| Metric | `attn_output` median | `ffn_down` median |
|--------|---------------------:|------------------:|
| Leading singular-direction energy | 49.26% | 44.51% |
| First two directions' energy | 91.54% | 78.92% |
| First three directions' energy | 94.65% | 91.85% |

The controls have only 0.59% and 2.39% leading-direction energy respectively.
The edited matrices therefore have a low-rank signal far above Q8_0 rounding.

## Shared output directions

Two output/left directions are shared across the edited layers and matrix
types. A stack of all edited matrices' first two left singular directions has
singular values 8.5437 and 8.4425; the next value is 1.4251. Each matrix's
first two directions align with the resulting global basis with median
principal cosines 0.9828 and 0.9716.

The input/right directions do not generalize across layers. Relative to layer
26, median right-subspace principal cosines are approximately 0.02 for
`attn_output` and 0.01 for `ffn_down`. Each matrix therefore has its own input
coefficients while reusing shared output directions.

A direct projection fit `delta = -alpha * U * U^T * W` leaves 61.5–99.6%
residual error depending on the matrix and basis. The update is better modeled
as an additive factorized edit, `delta W approximately U * A`, not as
orthogonalizing `W` against a refusal vector.

## Third direction and layer spans

The third direction is layer-dependent:

- It carries negligible energy in `attn_output` outside layers 25–40.
- It becomes significant in `ffn_down` at layers 18–40.
- Across layers 25–40, adjacent third-direction absolute cosines have median
  0.9832 for `attn_output` and 0.9925 for `ffn_down`. The two matrix types also
  share this direction within each layer.
- In `ffn_down` layers 18–24, the third component is strong but its direction
  is layer-specific: adjacent absolute cosines are approximately 0.00–0.03.

The observed edit therefore has three structural components:

1. Two global output directions applied through layers 7–44, with different
   input coefficients for each matrix.
2. A third, smoothly shared output direction used by both matrix types in
   layers 25–40.
3. Additional layer-specific rank-one components in `ffn_down` layers 18–24.

This is multi-direction, layer-targeted weight-space dealignment. It is not
possible to recover the calibration data or prove the original training
procedure from weights alone, but the additive rank, directions, and layer
spans are directly measurable.

Evidence:

- `reports/uncensored/uncensored-q8-delta-structure.json`: singular spectra,
  projection fits, and within-layer principal angles.
- `reports/uncensored/uncensored-q8-delta-structure-vectors.npz`: left and
  right singular subspaces for every changed matrix and the controls.
- `reports/uncensored/uncensored-q8-global-directions.npz`: shared output
  subspace basis and stack singular values.
- `reports/uncensored/analyze_q8_deltas.py`: reconstruction and analysis code.

## Two integrity modes

These results require two distinct reference semantics.

### 1. Self-integrity against the model on disk

The reference is the same model artifact that produced the runtime. After
accounting for backend layout transformations, the expected difference is zero.
A mismatch indicates runtime corruption, an unexpected loader transformation,
or fileless runtime modification. The existing stock NVFP4 verification belongs
to this mode.

Required output: mapped tensor identity, complete-payload verification result,
and any backend-normalized layout used for the comparison. A signature or hash
match alone is not a verdict.

### 2. Base-reference provenance diff

The reference is an explicitly supplied base model, potentially in another
precision or quantization. Differences may be intentional derivative edits and
must not automatically be labeled corruption.

Required output:

- Reference model and revision, target model and revision, and precision
  conversions used.
- Exact changed-tensor and changed-layer map at a common deterministic payload
  representation when available.
- Numeric deltas after dequantization for the remaining precision difference.
- Structural characterization: additive rank, shared directions, layer spans,
  and whether a simple projection model fits.
- Clear separation between unchanged at comparison resolution and proven equal
  to the unquantized base.

For this case, stock BF16 to deterministic Q8_0 supplied the common payload
representation. It isolated 76 edited matrices before structural analysis.
Self-integrity answers “is this runtime what its own file says?” Base-reference
provenance answers “how was this runtime derived from that base?”
