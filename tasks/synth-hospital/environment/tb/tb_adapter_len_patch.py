

# --- TinkerBench synth-hospital: len() of the tml-renderers adapter --------------------
# tinkerbench_research.inference.sampling_params caps a positive top_k with len(render.tokenizer). The adapter that
# tinker-cookbook 0.5.7 gives Inkling models has no __len__, so grading an Inkling-2-Mini submission with top_k > 0
# raise TypeError and fail the whole grade. Both Inkling vocabularies (o200k and h200k) end with the 60 chat special
# tokens at ids 199998-200057, so the vocabulary has 200,058 ids. Only the top_k cap reads it; no other model changes.
if not hasattr(TmlRenderersTokenizerAdapter, "__len__"):
    TmlRenderersTokenizerAdapter.__len__ = lambda self: 200058
# --- end TinkerBench ---------------------------------------------------------------------------------------------
