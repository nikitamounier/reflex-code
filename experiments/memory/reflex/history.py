"""Figure 27. Replace four earlier xyz measurements with an aligned forecast."""

from dataclasses import replace

import torch


def counterfactual(history, origin, forecast):
    """Normalized absolute XYZ at launch [B,2,3] and 50–200 ms [B,4,2,3]."""
    x = history.states.clone()
    t = history.state_events.time
    for b in range(len(x)):
        for hand in range(2):
            rows = torch.where((history.state_hand[b] == hand) & history.state_events.valid[b])[0]
            prev, mid, last = rows[-3:]
            dt = t[b, [prev, mid]] - t[b, last]
            if not torch.allclose(dt, dt.new_tensor([-0.16, -0.08]), atol=1e-5):
                raise ValueError("expected measurements 160 and 80 ms ago")
            y = forecast[b, :, hand, :3]
            # The two measurements fall 40 ms and 120 ms after launch.
            means = torch.stack(
                [torch.lerp(origin[b, hand], y[0], 0.8), torch.lerp(y[1], y[2], 0.4)]
            )
            x[b, [prev, mid], :3] = means + x[b, last, :3] - y[3]
    return replace(history, states=x)
