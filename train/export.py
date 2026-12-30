#!/usr/bin/env python3
"""The trained network as ONNX, checked against itself: export.py <work folder> <out.onnx>"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import Net


class Joints(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, picture):
        at, sure, _ = self.net(picture)
        return at, sure.exp()  # and how far off each joint may be, metres


net = Net().eval()
net.load_state_dict(torch.load(sys.argv[1] + '/last.pt', map_location='cpu')['kept'])
x = torch.rand(1, 2, 192, 192)
torch.onnx.export(Joints(net), (x,), sys.argv[2], input_names=['picture'], output_names=['joints', 'errors'], opset_version=18, dynamo=True, external_data=False)
import onnx
m = onnx.load(sys.argv[2])  # the exporter writes this computer's folders into every node
for part in (m, m.graph, *m.graph.node, *m.graph.value_info, *m.graph.input, *m.graph.output, *m.graph.initializer, *m.functions):
    part.doc_string = ''
    del part.metadata_props[:]
onnx.save(m, sys.argv[2])
import onnxruntime
got = onnxruntime.InferenceSession(sys.argv[2], providers=['CPUExecutionProvider']).run(None, {'picture': x.numpy()})[0]
print(os.path.getsize(sys.argv[2]) >> 20, 'MB, differs by', float(np.abs(got - net(x)[0].detach().numpy()).max()))
