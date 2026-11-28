"""Export the actual trained verifier to a portable int8 browser artifact."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from cataloggraph.models import CrossScorer, canonical_pair
from cataloggraph.data import write_json
from cataloggraph.controlled import development
from cataloggraph.metrics import classification, operating_threshold
from cataloggraph.unseen import read


class Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def run(folder, destination, reduce_range=False, validation_only=False):
    torch.set_num_threads(3)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cache = Path('artifacts/onnx') / destination.name
    cache.mkdir(parents=True, exist_ok=True)
    scorer = CrossScorer.load(folder, device='cpu')
    from transformers import AutoModelForSequenceClassification
    scorer.model = AutoModelForSequenceClassification.from_pretrained(folder, attn_implementation='eager')
    scorer.model.eval()
    tokenizer = scorer.tokenizer
    tokenizer.save_pretrained(destination)
    scorer.model.config.save_pretrained(destination)
    sample = tokenizer('A camera', 'A digital camera', return_tensors='pt')
    original = cache/'model.onnx'
    quantized = cache/'model-int8-channel.onnx'
    if not quantized.exists():
        torch.onnx.export(Export(scorer.model), (sample.input_ids, sample.attention_mask), str(original),
            input_names=['input_ids', 'attention_mask'], output_names=['logits'],
            dynamic_axes={'input_ids': {0:'batch', 1:'sequence'}, 'attention_mask':{0:'batch',1:'sequence'}, 'logits':{0:'batch'}},
            opset_version=17, dynamo=False)
        quantize_dynamic(str(original), str(quantized), weight_type=QuantType.QInt8, per_channel=True, reduce_range=reduce_range,
                         op_types_to_quantize=['MatMul', 'Gemm', 'Gather'])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(quantized), sess_options=options, providers=['CPUExecutionProvider'])
    def predict(pairs):
        out = []
        for offset in range(0, len(pairs)):
            t = scorer.tokens([canonical_pair(pairs[offset])])
            scores = session.run(None, {k:t[k].numpy() for k in ['input_ids','attention_mask']})[0]
            out.extend((1/(1+np.exp(np.clip(scores[:,0]-scores[:,1], -80, 80)))).tolist())
        return np.array(out)
    _, _, valid, labels = development()
    p = predict(valid)
    threshold = operating_threshold(labels, p)
    test_p=np.array([]);test_metrics=None;fp_error=None
    if not validation_only:
        test, y = read('test')
        test_p = predict(test)
        fp = scorer.predict_proba(test[:64], batch_size=8)
        test_metrics=classification(y,test_p,threshold)
        fp_error=float(np.max(np.abs(fp-test_p[:64])))
    report = dict(validation=classification(labels, p, threshold), test=test_metrics,
        fp32_probability_max_error_on_first64=fp_error,reduce_range=reduce_range,
        bytes=quantized.stat().st_size, source=str(folder), max_length=scorer.max_length,
        batch_size=1, quantization='dynamic int8, per-channel; one pair per call makes score caching independent of batch companions')
    parts = []
    with quantized.open('rb') as stream:
        while chunk := stream.read(20*1024*1024):
            name = f'weights-{len(parts):02d}.bin'
            (destination/name).write_bytes(chunk)
            parts.append(dict(file=name, bytes=len(chunk), sha256=hashlib.sha256(chunk).hexdigest()))
    manifest = dict(parts=parts, sha256=hashlib.file_digest(quantized.open('rb'),'sha256').hexdigest(),
        source_sha256=hashlib.file_digest((Path(folder)/'model.safetensors').open('rb'),'sha256').hexdigest(),
        serialization='plain', fields=['title','brand','description'], max_length=scorer.max_length,
        threshold=threshold, validation=report['validation'], test=report['test'], bytes=report['bytes'])
    write_json(destination/'manifest.json',manifest)
    write_json(f'reports/browser-{destination.name}.json',report)
    np.savez_compressed(cache/'probabilities.npz',validation=p,test=test_p)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',default='models/unseen-roberta/cross')
    p.add_argument('--destination',default='web/dist/models/accurate')
    p.add_argument('--reduce-range',action='store_true')
    p.add_argument('--validation-only',action='store_true')
    run(**vars(p.parse_args()))
