import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavedcs import UAVEDCSEnv, generate_plane
from uavedcs.policy import assign


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class OutboundGraphTest(unittest.TestCase):
    def test_repeat_capture_and_reset(self):
        for escape in (False, True):
            with self.subTest(escape=escape):
                self.check_graph(escape)

    def check_graph(self, escape):
        env = UAVEDCSEnv(outbound=True, objective='delivery_s')
        initial = env.reset(generate_plane(4, n=10, m=3, seed=47).cuda())
        state = initial.clone()
        keys = tuple(state.keys())
        raw = torch.zeros_like(state['legs'])
        raw[..., 2:6] = 60
        order = torch.tensor([2, 0, 1], device='cuda')

        def step():
            a, _, _ = assign(state, raw, 'U4', permutation=order, escape=escape)
            nxt = env.step(state.clone(False).set('action', a))['next']
            for key in keys:
                if state[key] is not nxt[key]:
                    state[key].copy_(nxt[key])
            return a

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = step()
        torch.cuda.current_stream().wait_stream(stream)
        for seed in [47, 83]:
            ref = env.reset(generate_plane(4, n=10, m=3, seed=seed).cuda())
            for key in keys:
                state[key].copy_(ref[key])
            for i in range(132):
                graph.replay()
                a, _, _ = assign(ref, raw, 'U4', permutation=order, escape=escape)
                torch.testing.assert_close(captured, a)
                ref = env.step(ref.set('action', a))['next']
                if i == 0:
                    self.assertTrue(state['commitment'].any())
                for k in ('commitment', 'state', 'delivery_s', 'last_charge_s', 'clock', 'tail_s'):
                    torch.testing.assert_close(state[k], ref[k])
                if ref['done'].all():
                    break
            self.assertTrue(state['success'].all())
            self.assertFalse(state['commitment'].any())
