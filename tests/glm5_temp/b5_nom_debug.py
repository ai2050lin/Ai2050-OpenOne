import json,sys,importlib.util
import numpy as np
spec=importlib.util.spec_from_file_location('b5','tests/gpt5/unaided_colour_b5_headline_confirm.py')
b5=importlib.util.module_from_spec(spec);sys.modules['b5']=b5;spec.loader.exec_module(b5)
qs_spec=b5.provisional_spec(b5.materials()[0]) if False else None
