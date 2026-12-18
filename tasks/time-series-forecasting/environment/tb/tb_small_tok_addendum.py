# --- TinkerBench: Inkling-2-Small also uses the h200k vocabulary on Tinker ---------------------------
# Appended after tb_mini_tok_patch.py (or an image's baked copy of it). tinker-cookbook 0.5.7 gives every Inkling the
# o200k vocabulary; Tinker serves thinkingmachines/Inkling-2-Small with h200k_base_chat (tinker-cookbook 0.6.1+
# maps it so). The adapter reads _TB_H200K_MODELS at call time, so adding Small here gives it the same h200k
# tokenizer as Mini.
_TB_H200K_SMALL = "thinkingmachines/Inkling-2-Small"
if _TB_H200K_SMALL not in _TB_H200K_MODELS:
    _TB_H200K_MODELS = (*_TB_H200K_MODELS, _TB_H200K_SMALL)
# --- end TinkerBench ---------------------------------------------------------------------------------------------
