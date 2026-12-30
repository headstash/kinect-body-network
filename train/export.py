#!/usr/bin/env python3
"""The trained network as ONNX, checked against itself: export.py <work folder> <out.onnx>"""
import inspect, os, sys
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
with torch.no_grad():
    want = net(x)[0].numpy()  # before exporting: the older exporter changes the network as it goes
new = dict(dynamo=True, external_data=False) if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}  # PyTorch 2.2, the last for Intel Macs, has only the older exporter, whose newest set of operators is 17
torch.onnx.export(Joints(net), (x,), sys.argv[2], input_names=['picture'], output_names=['joints', 'errors'], opset_version=18 if new else 17, **new)
import onnx
m = onnx.load(sys.argv[2])  # the exporter writes this computer's folders into every node
for part in (m, m.graph, *m.graph.node, *m.graph.value_info, *m.graph.input, *m.graph.output, *m.graph.initializer, *m.functions):
    part.doc_string = ''
    del part.metadata_props[:]
onnx.save(m, sys.argv[2])
import onnxruntime
got = onnxruntime.InferenceSession(sys.argv[2], providers=['CPUExecutionProvider']).run(None, {'picture': x.numpy()})[0]
print(os.path.getsize(sys.argv[2]) >> 20, 'MB, differs by', float(np.abs(got - want).max()))
sys.exit(int(np.abs(got - want).max() > 1e-3))
