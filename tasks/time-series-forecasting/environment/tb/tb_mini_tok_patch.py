

# --- TinkerBench: Inkling-2-Mini uses the h200k vocabulary on Tinker --------------------------------
# tinker-cookbook 0.5.7 gives every Inkling model the o200k_base_chat tokenizer, but Tinker serves
# thinkingmachines/Inkling-2-Mini with h200k_base_chat (as Inkling-2-Small): same chat special tokens and ids
# (199998-200057), a different base vocabulary, so o200k ids read as noise. tml-renderers 0.1.0 has no h200k tokenizer;
# this builds its O200kBaseChatTokenizer type from the h200k ranks (h200k_base.tiktoken, exported from tml-renderers
# 0.4.1's H200kBaseChatTokenizer), so the tml_v0 renderer and every encode/decode use the h200k vocabulary.
_TB_H200K_RANKS = "/usr/local/share/tb_h200k_base.tiktoken"
_TB_H200K_MODELS = ("thinkingmachines/Inkling-2-Mini",)
_tb_h200k_cache = []


def _tb_h200k_tokenizer():
    if not _tb_h200k_cache:
        from tml_renderers._tml_renderers import _o200k_base_chat_from_tiktoken

        with open(_TB_H200K_RANKS, encoding="utf-8") as f:
            _tb_h200k_cache.append(_o200k_base_chat_from_tiktoken(f.read()))
    return _tb_h200k_cache[0]


_tb_adapter_init = TmlRenderersTokenizerAdapter.__init__


def _tb_adapter_init_h200k(self, name_or_path: str):
    _tb_adapter_init(self, name_or_path)
    if str(name_or_path).split(":", 1)[0] in _TB_H200K_MODELS:
        self.tml_tokenizer = _tb_h200k_tokenizer()
        self.bos_token = self.tml_tokenizer.bos_token
        self.eos_token = self.tml_tokenizer.eos_token
        try:
            self.eos_token_id = int(self.tml_tokenizer.encode_special(self.eos_token))
        except Exception:
            self.eos_token_id = None


TmlRenderersTokenizerAdapter.__init__ = _tb_adapter_init_h200k
# --- end TinkerBench ---------------------------------------------------------------------------------------------
