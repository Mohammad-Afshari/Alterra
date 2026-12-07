import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from tokenizer import Tokenizer

with open("dataset.txt",encoding='utf-8') as f:
    text_data = f.read(10000000)

tknzr = Tokenizer(loading_bars=True)
tknzr.special_tokens += ['[INST]', '[/INST]']
tknzr.fit(text_data, 30000)

tknzr.save_configs("PATH","tok_confs")
